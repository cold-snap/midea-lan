"""Test AC Device."""

import asyncio
import logging
import threading
from collections.abc import Callable, Coroutine
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import pytest

from midealan.const import DeviceType, ProtocolVersion
from midealan.crc8 import calculate
from midealan.device import (
    TLS_DATA_TRANSMIT_TYPES,
    TLS_MIN_FRAME_LENGTH,
    MessageResult,
    MideaDevice,
    NoSupportedProtocol,
)
from midealan.devices.ac import (
    AC_MODEL_CAPABILITIES,
    CAPABILITY_QUERY_RETRY_INTERVAL,
    ACModelCapabilities,
    DeviceAttributes,
    MideaACDevice,
)
from midealan.devices.ac.message import (
    AIR_RECORD_POWER_OFF,
    AIR_RECORD_POWER_ON,
    BBControlLayout,
    CapabilitiesAdditionalQuery,
    CapabilitiesQuery,
    CapabilityTag,
    CapabilityValue,
    DisplayToggleMode,
    GroupOneQuery,
    GroupSevenQuery,
    GroupThreeQuery,
    GroupTwoQuery,
    GroupZeroQuery,
    HumidityQuery,
    MessageACResponse,
    MessageSubProtocolSet,
    PowerFormats,
    PowerQuery,
    PropertiesAirQuery,
    PropertiesCapsQuery,
    PropertiesCapsQuery1,
    PropertiesDefaultQuery,
    PropertiesSet,
    StateQuery,
    StateSet,
    SubProtocolAuxHeatingSet,
    SubProtocolFreshAirSet,
    SubProtocolIncrementalSet,
    SubProtocolQuery,
    SubProtocolQuery10,
    SubProtocolQuery11,
    SubProtocolQuery30,
    SubProtocolWiredFollowMeSet,
    ToggleDisplay,
)
from midealan.exceptions import MideaLanError, SocketException
from midealan.message import (
    ListTypes,
    MessageBase,
    MessageQueryAppliance,
    MessageType,
    ToshibaMessageRequest,
    encode_toshiba_frame,
)

# C0 body from the public capture in
# https://github.com/wuwentao/midea_ac_lan/issues/998
MODEL_220F4047_C0_BODY = bytes.fromhex(
    "c00150667f7f0000000c002e200b0003000000000000000058020000f0ff533d",
)

# Dedicated Toshiba layout: mode is the high nibble at byte 2, target is byte
# 4, temperatures are bytes 13/14, and their decimal nibbles are byte 15.
TOSHIBA_AC_C0_BODY = bytes.fromhex(
    "c001200030811e820f3c372164605035050000000000",
)


def _toshiba_ac_energy_body() -> bytes:
    """Build the v30 long A0 telemetry body."""
    body = bytearray(88)
    body[0] = ListTypes.A0
    body[81:85] = (12345).to_bytes(4, "big")
    body[85:88] = (678).to_bytes(3, "big")
    return bytes(body)


class TestMideaACDevice:
    """Test Midea AC Device."""

    device: MideaACDevice

    @pytest.fixture(autouse=True)
    def _setup_device(self) -> None:
        """Midea AC Device setup."""
        self.device = MideaACDevice(
            name="Test Device",
            device_id=1,
            ip_address="192.168.1.1",
            port=12345,
            token="AA",
            key="BB",
            device_protocol=ProtocolVersion.V1,
            model="test_model",
            subtype=1,
            customize='{"temperature_step": 1, "power_analysis_method": 2}',
        )

    def test_initial_attributes(self) -> None:
        """Test initial attributes."""
        assert self.device.attributes[DeviceAttributes.prompt_tone]
        assert not self.device.attributes[DeviceAttributes.power]
        assert self.device.attributes[DeviceAttributes.mode] == 0
        assert self.device.attributes[DeviceAttributes.target_temperature] == 24.0
        assert self.device.attributes[DeviceAttributes.fan_speed] == 102
        assert not self.device.attributes[DeviceAttributes.swing_vertical]
        assert not self.device.attributes[DeviceAttributes.swing_horizontal]
        assert not self.device.attributes[DeviceAttributes.follow_me]
        assert not self.device.attributes[DeviceAttributes.power_saving]
        assert not self.device.attributes[DeviceAttributes.out_silent]
        assert self.device.temperature_step == 1
        assert self.device.fresh_air_fan_speeds is not None
        assert DeviceAttributes.compressor_frequency in self.device.attributes
        assert not self.device.fresh_air_exhaust_fan_speeds

    @pytest.mark.parametrize(
        "model",
        [
            "00000Q11",
            "00000Q13",
            "00000Q14",
            "00000Q15",
            "00000Q17",
            "00000Q18",
            "00000Q19",
            "00000Q1B",
            "00000Q1C",
            "00000Q1E",
            "00000Q1F",
            "20601026",
        ],
    )
    def test_lua_fahrenheit_setpoint_models(self, model: str) -> None:
        """Apply the vendor lookup to every AC model with a matching profile."""
        device = self._make_device(model, 0)
        device._attributes[DeviceAttributes.temp_fahrenheit] = True

        assert device.uses_fahrenheit_setpoint
        assert device.target_temperature_for_display(16.5) == 61.0
        assert device.target_temperature_from_display(65) == 18.5

    def test_lua_fahrenheit_reverse_table_and_limits(self) -> None:
        """Honor explicit duplicate mappings and reported Celsius limits."""
        device = self._make_device("00000Q15", 0)
        device._attributes[DeviceAttributes.temp_fahrenheit] = True

        assert device.target_temperature_from_display(54) == 12.0
        assert device.target_temperature_from_display(59) == 15.0
        assert device.target_temperature_from_display(73) == 23.0
        assert device.target_temperature_from_display(82) == 28.0
        assert device.target_temperature_from_display(46) == 10.0

        device._attributes[DeviceAttributes.min_temperature] = 16.5
        device._attributes[DeviceAttributes.max_temperature] = 27.5
        assert device.target_temperature_from_display(60) == 16.5
        assert device.target_temperature_from_display(82) == 27.5

        device._attributes[DeviceAttributes.max_temperature] = 28.0
        assert device.target_temperature_from_display(82) == 28.0

        # A reported/customized range that does not overlap the Lua profile
        # must not push the converted value outside the vendor range.
        device._attributes[DeviceAttributes.min_temperature] = 40.0
        device._attributes[DeviceAttributes.max_temperature] = 45.0
        assert device.target_temperature_from_display(68) == 20.0

    def test_lua_fahrenheit_fallbacks_and_model_gate(self) -> None:
        """Use arithmetic fallbacks and leave unrelated profiles unchanged."""
        device = self._make_device("00000Q15", 0)
        device._attributes[DeviceAttributes.temp_fahrenheit] = True
        assert device.target_temperature_for_display(32.0) == pytest.approx(89.6)
        assert device.target_temperature_from_display(100) == 31.5

        # T_0000_AC_24.lua has no model/SN8 field and must not enable a lookup.
        variant_only_profile = self._make_device("24", 0)
        variant_only_profile._attributes[DeviceAttributes.temp_fahrenheit] = True
        assert not variant_only_profile.uses_fahrenheit_setpoint
        assert variant_only_profile.target_temperature_from_display(54) == 54

        extended_profile = self._make_device("20601026", 0)
        extended_profile._attributes[DeviceAttributes.temp_fahrenheit] = True
        assert extended_profile.target_temperature_from_display(46) == 8.0
        extended_profile._attributes[DeviceAttributes.min_temperature] = None
        extended_profile._attributes[DeviceAttributes.max_temperature] = None
        assert extended_profile.target_temperature_from_display(46) == 8.0

        standard_profile = self._make_device("00000Q15", 0)
        standard_profile._attributes[DeviceAttributes.temp_fahrenheit] = True
        assert standard_profile.target_temperature_from_display(46) == 10.0

        # Filename suffixes are Lua versions, not subtypes; the model alone
        # gates this behavior.
        other_subtype = self._make_device("00000Q15", 1234)
        other_subtype._attributes[DeviceAttributes.temp_fahrenheit] = True
        assert other_subtype.uses_fahrenheit_setpoint
        assert other_subtype.target_temperature_from_display(65) == 18.5

        device._attributes[DeviceAttributes.temp_fahrenheit] = False
        assert not device.uses_fahrenheit_setpoint
        assert device.target_temperature_for_display(20.0) == 20.0
        assert device.target_temperature_from_display(68.0) == 68.0

        unrelated = self._make_device("22259015", 0)
        unrelated._attributes[DeviceAttributes.temp_fahrenheit] = True
        assert not unrelated.uses_fahrenheit_setpoint
        assert unrelated.target_temperature_for_display(20.0) == 20.0
        assert unrelated.target_temperature_from_display(68.0) == 68.0

    @staticmethod
    def _make_device(
        model: str,
        subtype: int,
        *,
        sn8: str | None = None,
    ) -> MideaACDevice:
        """Create a model-specific AC device."""
        return MideaACDevice(
            name="Model Device",
            device_id=2,
            ip_address="192.168.1.2",
            port=12345,
            token="AA",
            key="BB",
            device_protocol=ProtocolVersion.V1,
            model=model,
            sn8=sn8,
            subtype=subtype,
            customize="",
        )

    @classmethod
    def _make_bb_legacy_device(
        cls,
        model: str = "23096633",
        subtype: int = 1,
    ) -> MideaACDevice:
        """Create a BB AC device with C0/02 incremental routing disabled."""
        device = cls._make_device(model, subtype)
        device._model_capabilities = replace(
            device._model_capabilities,
            has_bb_c002_incremental=False,
        )
        return device

    @staticmethod
    def _response(body: bytearray, message_type: int = 3) -> bytes:
        """Wrap an AC response body in a complete query/notify frame."""
        header = bytearray([0xAA, 0, 0xAC, 0, 0, 0, 0, 0, 1, message_type])
        header[1] = len(header) + len(body)
        frame = header + body
        frame.append(MessageBase.checksum(frame[1:]))
        return bytes(frame)

    @staticmethod
    def _b5_capability_response(*tags: int) -> bytes:
        """Build a B5 capability-query response advertising the given tags."""
        body = bytearray([ListTypes.B5, len(tags)])
        for tag in tags:
            body += bytes([tag & 0xFF, tag >> 8, 0x01, 0x01])
        body.append(0x00)
        header = bytearray([0xAA, 0, 0xAC, 0, 0, 0, 0, 0, 1, 3])
        header[1] = len(header) + len(body)
        frame = header + body
        frame.append(MessageBase.checksum(frame[1:]))
        return bytes(frame)

    def test_air_records_decode_from_a_live_notification(self) -> None:
        """Decode purify/humidify switches and the shared blower speed."""
        device = self._make_device("22019023", 44204)
        status = device.process_message(
            bytes.fromhex(
                "aa34ac00000000000105"
                "b5042700003202090150001e001e001d0033020a0250000058028a022a02"
                "3502070150002d2d4639011730",
            ),
        )
        assert status["humidify"] is False
        assert status["purify"] is False
        assert status["fresh_air_power"] is True
        # 0x0233 (fresh_air) power byte is 0x02 -> on, so the shared speed is
        # published; byte 1 == 0x50 (80) -> "high".
        assert status["auxiliary_fan_mode"] == "high"
        assert status["fresh_air_mode"] == "high"
        # The raw records are cached verbatim for echo-on-set.
        assert device._air_records[CapabilityTag.purify] == bytes.fromhex(
            "0150001e001e001d00",
        )
        assert device._air_records[CapabilityTag.humidify] == bytes.fromhex(
            "0150002d2d4639",
        )

    def test_air_set_preserves_reported_sensor_fields(self) -> None:
        """Echo the device record and change only the power byte on a switch."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            bytes.fromhex(
                "aa1aac00000000000105b5013202090228001e001e001c0001a21c",
            ),
        )
        assert device.get_attribute("purify") is True
        assert device.get_attribute("auxiliary_fan_mode") == "low"
        with patch.object(device, "build_send") as send:
            device.set_attribute("purify", False)
        message = send.call_args.args[0]
        assert message.body[0] == ListTypes.B0
        # Only the power byte flips 0x02 -> 0x01; speed and CO2/PM bytes stay.
        # The packed purify record (tag 0x0232, len 9) is echoed verbatim
        # except for that one byte.
        assert bytes.fromhex("3202090128001e001e001c00") in bytes(message.body)

    def test_shared_speed_write_targets_only_active_records(self) -> None:
        """Rewrite the shared speed byte of every currently-on record."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            bytes.fromhex(
                "aa34ac00000000000105"
                "b5042700003202090150001e001e001d0033020a0250000058028a022a02"
                "3502070150002d2d4639011730",
            ),
        )
        with patch.object(device, "build_send") as send:
            device.set_attribute("auxiliary_fan_mode", "low")
        message = send.call_args.args[0]
        body = bytes(message.body)
        # Only fresh_air (0x0233) reports power 0x02 (on); purify/humidify are
        # 0x01 (off). So just the fresh_air record carries the new shared speed
        # 0x28 (40 -> "low"), and its sensor bytes are preserved.
        assert bytes.fromhex("33020a0228000058028a022a02") in body
        # The inactive records are not rewritten/sent.
        assert bytes.fromhex("320209") not in body
        assert bytes.fromhex("350207") not in body

    def test_shared_speed_write_noop_when_all_air_off(self) -> None:
        """Send nothing when no air function is active to carry the speed."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            bytes.fromhex(
                "aa34ac00000000000103b103320200090164001e001e001f00"
                "3302000a0164000058028a023602350200070164002d2d463900bb00",
            ),
        )
        # Every record reports power 0x02 (B1 fresh_air encoding) but the
        # purify/humidify records use 0x01=off; shared-speed with no active
        # record sends nothing.
        with patch.object(device, "build_send") as send:
            device.set_attribute("auxiliary_fan_mode", "medium")
        send.assert_not_called()

    def test_air_capability_enabled_by_b5_advertisement(self) -> None:
        """Enable the air options on any model that advertises them in B5.

        This is the default capability-driven path, kept for generality: a model
        that is not force-enabled in AC_MODEL_CAPABILITIES still gains the
        controls if its B5 reply advertises the flags. The three air attributes
        are always declared regardless.
        """
        device = self._make_device("test_model", 1)
        assert "humidify" in device.attributes
        assert "purify" in device.attributes
        assert "auxiliary_fan_mode" in device.attributes
        # An ungated model with no advertisement offers no shared-blower options.
        assert device.auxiliary_fan_modes == []
        device.process_message(
            self._b5_capability_response(
                CapabilityTag.purify,
                CapabilityTag.fresh_air_1,
                CapabilityTag.humidify,
            ),
        )
        assert device.capabilities.get("purify")
        assert device.capabilities.get("humidify")
        assert device.auxiliary_fan_modes == ["low", "medium", "high", "full"]

    def test_air_capabilities_seeded_for_colmo_model(self) -> None:
        """Force-enable the air flags for the verified model without any B5.

        The COLMO hardware (22019023 / 44204) never advertises these flags, so
        the model gate seeds them at init and the controls become usable.
        """
        device = self._make_device("22019023", 44204)
        assert device.capabilities.get("purify")
        assert device.capabilities.get("fresh_air_1")
        assert device.capabilities.get("humidify")
        assert device.auxiliary_fan_modes == ["low", "medium", "high", "full"]

    def test_air_isolated_query_appended_for_colmo(self) -> None:
        """Append the isolated air query only for the gated model."""
        device = self._make_device("22019023", 44204)
        queries = device.build_query()
        air_queries = [q for q in queries if isinstance(q, PropertiesAirQuery)]
        assert len(air_queries) == 1
        assert air_queries[0].properties == (
            int(CapabilityTag.purify),
            int(CapabilityTag.humidify),
        )
        # The air tags never ride in the shared dynamic batches; see
        # https://github.com/wuwentao/midea_ac_lan/issues/987.
        for query in queries:
            if isinstance(query, (PropertiesCapsQuery, PropertiesCapsQuery1)):
                assert int(CapabilityTag.purify) not in query.properties
                assert int(CapabilityTag.humidify) not in query.properties

    def test_air_feature_absent_on_other_models(self) -> None:
        """Leave other models untouched: no seeding and no isolated query."""
        device = self._make_device("test_model", 1)
        assert not device.capabilities.get("purify")
        assert not device.capabilities.get("humidify")
        assert not device.capabilities.get("fresh_air_1")
        assert device.auxiliary_fan_modes == []
        assert not any(isinstance(q, PropertiesAirQuery) for q in device.build_query())
        # The shared attributes still exist, at their defaults.
        assert device.get_attribute("purify") is None
        assert device.get_attribute("auxiliary_fan_mode") is None

    def test_air_customize_can_disable_seeded_capability(self) -> None:
        """Keep customize able to override a seeded air flag (high priority)."""
        device = MideaACDevice(
            name="COLMO Custom Device",
            device_id=2,
            ip_address="192.168.1.2",
            port=12345,
            token="AA",
            key="BB",
            device_protocol=ProtocolVersion.V1,
            model="22019023",
            subtype=44204,
            customize='{"capabilities": {"purify": false}}',
        )
        # Customize overrides the seed for purify; humidify/fresh_air remain, so
        # the shared blower options stay available.
        assert not device.capabilities.get("purify")
        assert device.capabilities.get("humidify")
        assert device.auxiliary_fan_modes == ["low", "medium", "high", "full"]

    def test_air_set_noop_without_a_reported_record(self) -> None:
        """Send nothing for a switch whose record the device never reported."""
        device = self._make_device("22019023", 44204)
        # Only the humidify record was reported; a purify set has nothing to
        # echo, so no frame is built.
        device.process_message(
            bytes.fromhex("aa15ac00000000000105b50135020602282d2d463943"),
        )
        assert device.get_attribute("humidify") is True
        with patch.object(device, "build_send") as send:
            device.set_attribute("purify", True)
            # An unknown shared-blower mode has no matching speed, so nothing
            # is sent either.
            device.set_attribute("auxiliary_fan_mode", "turbo")
        send.assert_not_called()

    def test_humidify_set_sends_air_frame_for_gated_model(self) -> None:
        """Humidify is settable through the air dispatch, not silently dropped.

        humidify is a read-only sensor name on plain ACs, so it used to sit in
        the set_attribute exclusion list; the air feature reuses the name as a
        writable switch, so the exclusion was removed and the set must now reach
        _make_air_record_set and emit a frame.
        """
        device = self._make_device("22019023", 44204)
        device.process_message(
            bytes.fromhex("aa15ac00000000000105b50135020602282d2d463943"),
        )
        assert device.get_attribute("humidify") is True
        with patch.object(device, "build_send") as send:
            device.set_attribute("humidify", False)
        message = send.call_args.args[0]
        # The humidify record (tag 0x0235) is echoed with only the power byte
        # flipped 0x02 -> 0x01; the shared speed and sensor bytes are preserved.
        assert bytes.fromhex("35020601282d2d4639") in bytes(message.body)

    def test_humidify_set_noop_on_plain_ac(self) -> None:
        """Setting humidify on a model with no air record stays a no-op."""
        device = self._make_device("test_model", 1)
        with patch.object(device, "build_send") as send:
            device.set_attribute("humidify", True)
        send.assert_not_called()

    def test_air_query_armed_by_b5_advertisement_on_other_models(self) -> None:
        """A non-gated model that advertises the flags gets the isolated query.

        This is the default "query capabilities then enable" path: once B5
        reports purify/humidify, build_query appends the isolated air query so
        the exposed auxiliary_fan_modes control has a record to act on, instead
        of showing a control that can never take effect.
        """
        device = self._make_device("test_model", 1)
        # Before any advertisement there is nothing to query.
        assert not any(isinstance(q, PropertiesAirQuery) for q in device.build_query())
        device.process_message(
            self._b5_capability_response(
                CapabilityTag.purify,
                CapabilityTag.humidify,
            ),
        )
        air_queries = [
            q for q in device.build_query() if isinstance(q, PropertiesAirQuery)
        ]
        assert len(air_queries) == 1
        assert air_queries[0].properties == (
            int(CapabilityTag.purify),
            int(CapabilityTag.humidify),
        )

    def test_enable_uses_active_shared_speed_not_stale_record(self) -> None:
        """Enabling a function adopts the live shared speed of an active record.

        The purify/fresh_air/humidify records share one physical blower. With
        fresh air running at 40 and a stale purify record cached at 80, enabling
        purify must write the live 40, not shove the shared blower back to 80.
        """
        device = self._make_device("22019023", 44204)
        device._air_records[CapabilityTag.fresh_air_1] = bytearray(
            bytes.fromhex("0228000058028a022a02"),  # on, speed 0x28 (40)
        )
        device._air_records[CapabilityTag.purify] = bytearray(
            bytes.fromhex("0150001e001e001d00"),  # off, stale speed 0x50 (80)
        )
        with patch.object(device, "build_send") as send:
            device.set_attribute("purify", True)
        body = bytes(send.call_args.args[0].body)
        # purify powered on at the live shared speed 0x28 (40), not stale 0x50.
        assert bytes.fromhex("3202090228001e001e001d00") in body
        assert bytes.fromhex("3202090250001e001e001d00") not in body

    def test_enable_uses_own_speed_when_all_air_off(self) -> None:
        """Enabling a function with every record off keeps the record's own speed.

        With no air function currently running there is no live shared speed to
        adopt, so _effective_air_speed falls back to the record's own last
        reported speed rather than inventing one.
        """
        device = self._make_device("22019023", 44204)
        device._air_records[CapabilityTag.purify] = bytearray(
            bytes.fromhex("0150001e001e001d00"),  # off, own speed 0x50 (80)
        )
        with patch.object(device, "build_send") as send:
            device.set_attribute("purify", True)
        body = bytes(send.call_args.args[0].body)
        # Powered on at its own reported speed 0x50: no active record to borrow.
        assert bytes.fromhex("3202090250001e001e001d00") in body

    def test_followup_air_set_builds_on_commanded_state(self) -> None:
        """A rapid second air set sees the state the first set just commanded.

        _make_air_record_set echoes the cached records; without mirroring a
        just-sent frame into the cache, setting purify off then changing the
        shared speed before a status reply would re-send purify as powered on.
        """
        device = self._make_device("22019023", 44204)
        device._air_records[CapabilityTag.purify] = bytearray(
            bytes.fromhex("0250001e001e001d00"),  # purify on, speed 80
        )
        device._air_records[CapabilityTag.fresh_air_1] = bytearray(
            bytes.fromhex("0250000058028a022a02"),  # fresh_air on, speed 80
        )
        with patch.object(device, "build_send") as send:
            device.set_attribute("purify", False)
            device.set_attribute("auxiliary_fan_mode", "low")
        # The second (speed) frame must not re-power purify: the first set's
        # commanded off-state was mirrored into the cache, so only the still-on
        # fresh_air record carries the new shared speed.
        second = bytes(send.call_args_list[1].args[0].body)
        assert bytes.fromhex("320209") not in second
        assert bytes.fromhex("3302") in second

    @pytest.mark.parametrize(
        ("attr", "value", "power", "speed"),
        [
            ("fresh_air_power", True, True, 80),
            ("fresh_air_power", False, False, 80),
            ("fresh_air_mode", "off", False, 80),
            ("fresh_air_mode", False, False, 80),
            ("fresh_air_fan_speed", 0, False, 80),
            ("fresh_air_mode", "medium", True, 60),
            ("fresh_air_fan_speed", 40, True, 40),
        ],
    )
    def test_fresh_air_after_shared_speed_change(
        self,
        attr: str,
        value: bool | str | int,
        power: bool,
        speed: int,
    ) -> None:
        """A second command before read-back must not undo the pending gear."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            self._response(bytearray.fromhex("b50133020a0228000058028a022a020100"), 5),
        )
        with patch.object(device, "build_send") as send:
            device.set_attribute("auxiliary_fan_mode", "high")
            device.set_attribute(attr, value)
        assert send.call_args.args[0].fresh_air_1 == [power, speed]

    def test_failed_shared_speed_change_preserves_fresh_air_speed(self) -> None:
        """A failed send must not update either source of the next command."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            self._response(bytearray.fromhex("b50133020a0228000058028a022a020100"), 5),
        )
        with (
            patch.object(device, "build_send", side_effect=SocketException),
            pytest.raises(SocketException),
        ):
            device.set_attribute("auxiliary_fan_mode", "high")
        assert device._air_records[CapabilityTag.fresh_air_1][1] == 40
        assert device.get_attribute("fresh_air_fan_speed") == 40

    def test_latest_active_air_speed_survives_partial_replies(self) -> None:
        """A fresh-air update changes the blower even when purify arrived first."""
        device = self._make_device("22019023", 44204)
        for body, expected in (
            ("b5013202090228001e001e001d000100", "low"),
            ("b50133020a0228000058028a022a020100", "low"),
            ("b50133020a0250000058028a022a020100", "high"),
            ("b5013502070128002d2d46390100", "high"),
            ("b50133020a0150000058028a022a020100", "high"),
        ):
            status = device.process_message(self._response(bytearray.fromhex(body), 5))
            assert status["auxiliary_fan_mode"] == expected
        with patch.object(device, "build_send") as send:
            device.set_attribute("humidify", True)
        assert send.call_args.args[0].air_records[CapabilityTag.humidify][1] == 80

    def test_fresh_air_command_updates_other_active_air_records(self) -> None:
        """A rapid enable uses the new fresh-air gear before read-back."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            self._response(
                bytearray.fromhex(
                    "b5033202090228001e001e001d0033020a0228000058028a022a02"
                    "3502070128002d2d46390100",
                ),
                5,
            ),
        )
        with patch.object(device, "build_send") as send:
            device.set_attribute("fresh_air_mode", "high")
            device.set_attribute("humidify", True)
        assert send.call_args.args[0].air_records[CapabilityTag.humidify][1] == 80

    @pytest.mark.parametrize("active", [True, False])
    def test_purify_reply_updates_running_fresh_air(self, active: bool) -> None:
        """Only running fresh air follows a purify-only speed report."""
        device = self._make_device("22019023", 44204)
        power = "02" if active else "01"
        device.process_message(
            self._response(
                bytearray.fromhex(f"b50133020a{power}28000058028a022a020100"),
                5,
            ),
        )
        status = device.process_message(
            self._response(bytearray.fromhex("b5013202090250001e001e001d000100"), 5),
        )
        if active:
            assert status["fresh_air_fan_speed"] == 80
            assert status["fresh_air_mode"] == "high"
        else:
            assert device.get_attribute("fresh_air_mode") == "off"
            assert device._air_records[CapabilityTag.fresh_air_1][1] == 40
        with patch.object(device, "build_send") as send:
            device.set_attribute("fresh_air_power", True)
        assert send.call_args.args[0].fresh_air_1 == [True, 80 if active else 40]

    def test_inactive_air_reply_does_not_override_running_speed(self) -> None:
        """An isolated purify reply cannot change the speed of running fresh air."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            self._response(bytearray.fromhex("b50133020a0228000058028a022a020100"), 5),
        )
        status = device.process_message(
            self._response(bytearray.fromhex("b5013202090150001e001e001d000100"), 5),
        )
        assert status["auxiliary_fan_mode"] == "low"

    @pytest.mark.parametrize("attr", ["purify", "humidify"])
    def test_silent_is_not_a_shared_gear(self, attr: str) -> None:
        """Fresh air accepts 20, but enabling another function needs a valid gear."""
        device = self._make_device("22019023", 44204)
        device.process_message(
            self._response(
                bytearray.fromhex(
                    "b5033202090150001e001e001d0033020a0228000058028a022a02"
                    "3502070150002d2d46390100",
                ),
                5,
            ),
        )
        with patch.object(device, "build_send") as send:
            device.set_attribute("fresh_air_mode", "silent")
            assert send.call_args.args[0].fresh_air_1 == [True, 20]
            device.set_attribute("fresh_air_power", True)
            assert send.call_args.args[0].fresh_air_1 == [True, 20]
            device.set_attribute(attr, True)
        assert send.call_args.args[0].air_records[CapabilityTag[attr]][1] == 40

    def test_air_cache_unchanged_when_send_fails(self) -> None:
        """A failed air send leaves the record cache untouched (no optimism).

        The cache is mirrored only after build_send returns, so a send that
        raises must not leave the commanded state committed.
        """
        device = self._make_device("22019023", 44204)
        device._air_records[CapabilityTag.purify] = bytearray(
            bytes.fromhex("0250001e001e001d00"),  # purify on
        )
        with (
            patch.object(device, "build_send", side_effect=SocketException),
            pytest.raises(SocketException),
        ):
            device.set_attribute("purify", False)
        # Still powered on: the optimistic update never ran.
        assert device._air_records[CapabilityTag.purify][0] == AIR_RECORD_POWER_ON

    def test_fresh_air_write_mirrors_cached_shared_record(self) -> None:
        """A fresh-air write folds its sent power/speed into the 0x0233 record.

        fresh_air_power/fresh_air_mode write the fresh_air_1 field, not
        air_records, yet 0x0233 shares the one blower. Mirroring the sent
        power/speed keeps _effective_air_speed and the "all air off" check in
        step with the command until the next device report arrives.
        """
        device = self._make_device("22019023", 44204)
        device._fresh_air_version = DeviceAttributes.fresh_air_1
        device._air_records[CapabilityTag.fresh_air_1] = bytearray(
            bytes.fromhex("0228000058028a022a02"),  # on, speed 0x28 (40)
        )
        # Raising the shared speed mirrors on/80 into the cached record,
        # preserving the trailing sensor bytes.
        with patch.object(device, "build_send"):
            device.set_attribute("fresh_air_mode", "high")
        assert bytes(device._air_records[CapabilityTag.fresh_air_1]) == bytes.fromhex(
            "0250000058028a022a02",  # still on, speed now 0x50 (80), tail kept
        )
        # Turning fresh air off mirrors the off power byte, so it stops counting
        # as an active shared-blower record.
        with patch.object(device, "build_send") as send:
            device.set_attribute("fresh_air_power", False)
        assert send.call_args.args[0].fresh_air_1 == [False, 80]
        assert device._air_records[CapabilityTag.fresh_air_1][0] == AIR_RECORD_POWER_OFF

    def test_customize_accepts_bcd_energy_binary_power_format(self) -> None:
        """Test customize can select BCD energy with binary realtime power."""
        device = MideaACDevice(
            name="Custom Power Format Device",
            device_id=1,
            ip_address="192.168.1.1",
            port=12345,
            token="AA",
            key="BB",
            device_protocol=ProtocolVersion.V1,
            model="test_model",
            subtype=1,
            customize='{"power_analysis_method": 101}',
        )

        assert device._power_analysis_method == PowerFormats.BCD_ENERGY_BINARY_POWER

    @pytest.mark.parametrize(
        ("model", "subtype"),
        [
            ("00000Q16", 16),
            ("00000Q1B", 16),
            ("00000Q1F", 16),
            ("00000Q15", 0),
            ("00000Q15", 8),
        ],
    )
    def test_binary_power_analysis_is_default_for_model_subtype_pair(
        self,
        model: str,
        subtype: int,
    ) -> None:
        """Apply method 12 only to explicitly supported model/subtype pairs."""
        device = self._make_device(model, subtype)

        assert device._default_power_analysis_method == PowerFormats.BINARY1
        assert device._power_analysis_method == PowerFormats.BINARY1

    @pytest.mark.parametrize(
        ("model", "subtype"),
        [("00000Q1B", 0), ("00000Q1F", 44204), ("00000Q1B", 44204)],
    )
    def test_unverified_power_analysis_pairs_keep_bcd_default(
        self,
        model: str,
        subtype: int,
    ) -> None:
        """Keep BCD for variants without binary-format evidence."""
        device = self._make_device(model, subtype)

        assert device._default_power_analysis_method == PowerFormats.BCD
        assert device._power_analysis_method == PowerFormats.BCD

    def test_power_analysis_customize_overrides_model_default(self) -> None:
        """Keep an explicit power analysis customization over the model default."""
        device = MideaACDevice(
            name="Customized Power Format Device",
            device_id=1,
            ip_address="192.168.1.1",
            port=12345,
            token="AA",
            key="BB",
            device_protocol=ProtocolVersion.V1,
            model="00000Q1B",
            subtype=16,
            customize='{"power_analysis_method": 1}',
        )

        assert device._default_power_analysis_method == PowerFormats.BINARY1
        assert device._power_analysis_method == PowerFormats.BCD

    def test_power_analysis_customize_can_enable_binary_for_other_subtype(self) -> None:
        """Allow users to opt into binary decoding for another subtype."""
        device = MideaACDevice(
            name="Customized Power Format Device",
            device_id=1,
            ip_address="192.168.1.1",
            port=12345,
            token="AA",
            key="BB",
            device_protocol=ProtocolVersion.V1,
            model="00000Q1F",
            subtype=44204,
            customize='{"power_analysis_method": 12}',
        )

        assert device._default_power_analysis_method == PowerFormats.BCD
        assert device._power_analysis_method == PowerFormats.BINARY1

    def test_set_attribute(self) -> None:
        """Test set attribute."""
        with (
            patch.object(self.device, "send_message_v2") as mock_build_send,
            patch(
                "midealan.devices.ac.MessageACResponse",
            ) as mock_message_response,
        ):
            self.device.set_attribute(DeviceAttributes.power.value, True)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.power.value, False)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.mode.value, 2)
            mock_build_send.assert_called()

            self.device.set_target_temperature(26, 2)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.prompt_tone.value, False)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.screen_display.value, False)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.breezeless.value, False)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.indirect_wind.value, False)
            mock_build_send.assert_called()

            self.device.set_attribute(
                DeviceAttributes.screen_display_alternate.value,
                False,
            )
            mock_build_send.assert_called()

            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = True
            mock_message.timer = 30
            mock_message.fresh_air_power = False
            mock_message.fresh_air_1 = 1

            self.device.process_message(b"")

            self.device.set_attribute(DeviceAttributes.fresh_air_power.value, True)
            mock_build_send.assert_called()

            mock_message.fresh_air_1 = None
            mock_message.fresh_air_2 = 1
            self.device.process_message(b"")

            self.device.set_attribute(DeviceAttributes.fresh_air_mode.value, "Medium")
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.fresh_air_fan_speed.value, 50)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.comfort_mode.value, True)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.power_saving.value, True)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.fresh_air_mode.value, False)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.out_silent.value, True)
            mock_build_send.assert_called()

            self.device.set_attribute(DeviceAttributes.out_silent.value, False)
            mock_build_send.assert_called()

    def test_set_attribute_angles_and_rate_select(self) -> None:
        """Test set attribute for wind angles and rate select."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.wind_lr_angle.value, "left")
            message = mock_build_send.call_args[0][0]
            assert message.wind_lr_angle == 1

            self.device.set_attribute(DeviceAttributes.wind_ud_angle.value, "up")
            message = mock_build_send.call_args[0][0]
            assert message.wind_ud_angle == 1

            # 5-level device: "40" maps back to raw value 40
            self.device._capabilities["rate_select"] = 2
            self.device.set_attribute(DeviceAttributes.rate_select.value, "40")
            message = mock_build_send.call_args[0][0]
            assert message.rate_select == 40

            # 2-level device: only 50/75/100 are valid gears
            self.device._capabilities["rate_select"] = 1
            self.device.set_attribute(DeviceAttributes.rate_select.value, "75")
            message = mock_build_send.call_args[0][0]
            assert message.rate_select == 75

            # Value not in the active level map resolves to None
            self.device.set_attribute(DeviceAttributes.rate_select.value, "40")
            message = mock_build_send.call_args[0][0]
            assert message.rate_select is None

    @pytest.mark.parametrize(
        ("capability_value", "expected_byte"),
        [(0x01, 0x01), (0x02, 0x02), (0x03, 0x03), (True, 0x03), (None, 0x03)],
    )
    def test_out_silent_uses_capability_activation_value(
        self,
        capability_value: int | bool | None,
        expected_byte: int,
    ) -> None:
        """Test out_silent uses a numeric B5 value and keeps the legacy fallback."""
        if capability_value is not None:
            self.device._capabilities[DeviceAttributes.out_silent.value] = (
                capability_value
            )

        message = self.device.make_newprotocol_message_set(
            DeviceAttributes.out_silent,
            True,
        )

        # prompt_tone is packed first; the 0xCD value is the second property.
        assert message.body[9] == expected_byte

    def test_set_attribute_fresh_air_mode_named_speed(self) -> None:
        """Test set attribute for fresh air mode with a named fan speed."""
        self.device._fresh_air_version = DeviceAttributes.fresh_air_1
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.fresh_air_mode.value, "medium")
            message = mock_build_send.call_args[0][0]
            assert message.fresh_air_1 == [True, 60]

            self.device.set_attribute(DeviceAttributes.fresh_air_mode.value, "off")
            message = mock_build_send.call_args[0][0]
            assert message.fresh_air_1 == [False, 0]

    def test_newprotocol_fresh_air_without_detected_version(self) -> None:
        """Fresh-air controls remain unset until a protocol version is detected."""
        self.device._fresh_air_version = None

        power = self.device.make_newprotocol_message_set(
            DeviceAttributes.fresh_air_power,
            True,
        )
        speed = self.device.make_newprotocol_message_set(
            DeviceAttributes.fresh_air_fan_speed,
            60,
        )

        assert power.fresh_air_1 is None
        assert power.fresh_air_2 is None
        assert speed.fresh_air_1 is None
        assert speed.fresh_air_2 is None

    def test_fresh_air_mode_full_speed(self) -> None:
        """A speed at the highest threshold exhausts the preset lookup."""
        assert (
            self.device._fresh_air_mode(
                True,
                100,
                MideaACDevice._fresh_air_fan_speeds,
            )
            == "full"
        )

    def test_set_screen_display_is_idempotent(self) -> None:
        """screen_display toggles only when the requested state differs.

        The firmware exposes a toggle-only command, so setting the switch to
        its current state must send nothing; only a differing request emits a
        single ToggleDisplay.
        https://github.com/wuwentao/midea_ac_lan/issues/623
        """
        with patch.object(self.device, "build_send") as mock_build_send:
            # Currently off: turning off again is a no-op.
            self.device._attributes[DeviceAttributes.screen_display] = False
            self.device.set_attribute(DeviceAttributes.screen_display.value, False)
            mock_build_send.assert_not_called()

            # Currently off: turning on sends one toggle.
            self.device.set_attribute(DeviceAttributes.screen_display.value, True)
            mock_build_send.assert_called_once()
            assert isinstance(mock_build_send.call_args[0][0], ToggleDisplay)

            mock_build_send.reset_mock()

            # Currently on: turning on again is a no-op.
            self.device._attributes[DeviceAttributes.screen_display] = True
            self.device.set_attribute(DeviceAttributes.screen_display.value, True)
            mock_build_send.assert_not_called()

            # Currently on: turning off sends one toggle.
            self.device.set_attribute(DeviceAttributes.screen_display.value, False)
            mock_build_send.assert_called_once()
            assert isinstance(mock_build_send.call_args[0][0], ToggleDisplay)
            assert mock_build_send.call_args[0][0].mode == DisplayToggleMode.LEGACY

    @pytest.mark.parametrize(
        ("model", "sn8"),
        [("00000Q13", None), ("marketing-name", "00000Q13")],
    )
    def test_set_screen_display_uses_lua_frame_for_q13(
        self,
        model: str,
        sn8: str | None,
    ) -> None:
        """Models with a verified Lua toggle use its dedicated body."""
        self.device._model = model
        self.device._sn8 = sn8
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device._attributes[DeviceAttributes.screen_display] = False
            self.device.set_attribute(DeviceAttributes.screen_display.value, True)
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, ToggleDisplay)
            assert message.mode == DisplayToggleMode.LUA_61

    @pytest.mark.parametrize(
        ("model", "sn8"),
        [
            ("22040023", None),
            ("marketing-name", "22040023"),
            ("22390001", None),
            ("marketing-name", "22390001"),
            ("22390003", None),
            ("marketing-name", "22390003"),
        ],
    )
    def test_set_screen_display_uses_c1_lua_frame(
        self,
        model: str,
        sn8: str | None,
    ) -> None:
        """Models with a C1 Lua toggle select its longer display body."""
        self.device._model = model
        self.device._sn8 = sn8
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device._attributes[DeviceAttributes.screen_display] = False
            self.device.set_attribute(DeviceAttributes.screen_display.value, True)
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, ToggleDisplay)
            assert message.mode == DisplayToggleMode.LUA_C1

    @pytest.mark.parametrize(
        ("model", "sn8"),
        [
            ("24", None),
            ("marketing-name", "24"),
            ("75", None),
            ("marketing-name", "75"),
        ],
    )
    def test_lua_protocol_ids_do_not_select_display_frame(
        self,
        model: str,
        sn8: str | None,
    ) -> None:
        """Lua protocol IDs are not device model/SN8 routing keys."""
        self.device._model = model
        self.device._sn8 = sn8
        assert self.device._display_toggle_mode() == DisplayToggleMode.LEGACY

    def test_set_attribute_eco_mode_resets_exclusive_modes(self) -> None:
        """Test eco mode set resets comfort and frost protect on general set."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.eco_mode.value, True)
            message = mock_build_send.call_args[0][0]
            assert message.eco_mode is True
            assert message.boost_mode is False
            assert message.sleep_mode is False
            assert message.comfort_mode is False
            assert message.frost_protect is False

    def test_set_aux_heat_mode_aux_only(self) -> None:
        """aux_only sets independent_ptc and forces heat + power on."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_only",
            )
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, StateSet)
            assert message.independent_ptc is True
            assert message.aux_heating is False
            assert message.power is True
            assert message.mode == 4  # HEAT_MODE

    def test_set_aux_heat_mode_aux_heat(self) -> None:
        """aux_heat sets PTCValue (aux_heating), not independent_ptc."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_heat",
            )
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, StateSet)
            assert message.aux_heating is True
            assert message.independent_ptc is False
            assert message.power is True
            assert message.mode == 4  # HEAT_MODE

    def test_set_aux_heat_mode_from_dry_clears_dry_and_fan(self) -> None:
        """Forcing heat from DRY clears the dry flag and forces fan to AUTO."""
        self.device._attributes[DeviceAttributes.mode] = 3  # DRY_MODE
        self.device._attributes[DeviceAttributes.dry] = True
        self.device._attributes[DeviceAttributes.fan_speed] = 40
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_only",
            )
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, StateSet)
            assert message.mode == 4  # HEAT_MODE
            assert message.dry is False
            assert message.fan_speed == 102
        # The cache mirrors the dry/fan_speed actually sent, so a follow-up
        # write rebuilt from the cache does not resend the stale DRY state.
        assert self.device.attributes[DeviceAttributes.dry] is False
        assert self.device.attributes[DeviceAttributes.fan_speed] == 102

    def test_set_aux_heat_mode_off(self) -> None:
        """Turn off clears both electric aux-heat flags without forcing heat."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.aux_heat_mode.value, "off")
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, StateSet)
            assert message.aux_heating is False
            assert message.independent_ptc is False

    def test_set_aux_heat_mode_unknown_is_ignored(self) -> None:
        """An unknown aux_heat_mode value sends nothing."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "bogus",
            )
            mock_build_send.assert_not_called()

    def test_set_aux_heat_mode_syncs_cache_after_send(self) -> None:
        """A successful aux_only send updates the cache so a follow-up keeps it."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_only",
            )
        # Cache now reflects the commanded state ...
        assert self.device.attributes[DeviceAttributes.aux_heat_mode] == "aux_only"
        assert self.device.attributes[DeviceAttributes.power] is True
        assert self.device.attributes[DeviceAttributes.mode] == 4  # HEAT_MODE
        # ... so an unrelated full-state write rebuilt from the cache keeps the
        # independent_ptc bit instead of clearing it.
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_target_temperature(24, None)
            follow_up = mock_build_send.call_args[0][0]
            assert isinstance(follow_up, StateSet)
            assert follow_up.independent_ptc is True

    def test_set_aux_heat_mode_not_cached_when_send_fails(self) -> None:
        """A failed send must not commit power/mode to the cache."""
        self.device._attributes[DeviceAttributes.power] = False
        self.device._attributes[DeviceAttributes.mode] = 1
        with (
            patch.object(self.device, "build_send", side_effect=OSError("send failed")),
            pytest.raises(OSError, match="send failed"),
        ):
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_only",
            )
        assert self.device.attributes[DeviceAttributes.aux_heat_mode] == "off"
        assert self.device.attributes[DeviceAttributes.power] is False
        assert self.device.attributes[DeviceAttributes.mode] == 1

    def test_legacy_aux_heating_overrides_aux_only(self) -> None:
        """An explicit aux_heating=False clears a cached aux_only state."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_only",
            )
        assert self.device.attributes[DeviceAttributes.aux_heat_mode] == "aux_only"
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.aux_heating.value, False)
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, StateSet)
            assert message.independent_ptc is False
            assert message.aux_heating is False
        # The cache follows the legacy command, so aux_only is cleared.
        assert self.device.attributes[DeviceAttributes.aux_heat_mode] == "off"

    def test_set_aux_heat_mode_aux_only_subprotocol_fallback(self) -> None:
        """The BB subprotocol has no independent_ptc, so aux_only uses PTC."""
        self.device._used_subprotocol = True
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_only",
            )
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, MessageSubProtocolSet)
            # No independent_ptc field on the subprotocol frame; the ordinary
            # PTC flag is enabled instead so electric heat still turns on.
            assert message.aux_heating is True
            assert not hasattr(message, "independent_ptc")
            assert message.power is True
            assert message.mode == 4  # HEAT_MODE

    def test_set_aux_heat_mode_aux_heat_subprotocol(self) -> None:
        """aux_heat on the BB subprotocol uses the ordinary PTC flag only."""
        self.device._used_subprotocol = True
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(
                DeviceAttributes.aux_heat_mode.value,
                "aux_heat",
            )
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, MessageSubProtocolSet)
            # The subprotocol frame has no independent_ptc field; aux_heat maps
            # to the ordinary PTC flag and does not trigger the aux_only
            # fallback branch.
            assert message.aux_heating is True
            assert not hasattr(message, "independent_ptc")
            assert message.power is True
            assert message.mode == 4  # HEAT_MODE

    def test_legacy_aux_heating_subprotocol_no_independent_ptc(self) -> None:
        """Legacy aux_heating on the subprotocol frame skips independent_ptc."""
        self.device._used_subprotocol = True
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.aux_heating.value, True)
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, MessageSubProtocolSet)
            # No independent_ptc attribute exists to clear on the subprotocol
            # frame, but the cache is still resynced from the command.
            assert message.aux_heating is True
            assert not hasattr(message, "independent_ptc")
        assert self.device.attributes[DeviceAttributes.aux_heat_mode] == "aux_heat"

    def test_process_message_derives_aux_heat_mode(self) -> None:
        """aux_heat_mode is derived from the two status flags, aux_only wins."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_response:
            mock_message = mock_response.return_value
            mock_message.used_subprotocol = False
            mock_message.fresh_air_power = False
            mock_message.independent_ptc = True
            mock_message.aux_heating = True
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.aux_heat_mode.value] == "aux_only"

    def test_set_attribute_mode_change_from_dry(self) -> None:
        """Test mode change out of dry mode forces fan speed to auto."""
        self.device._attributes[DeviceAttributes.mode] = 3  # DRY_MODE
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.mode.value, 1)
            message = mock_build_send.call_args[0][0]
            assert message.mode == 1
            assert message.power is True
            assert message.dry is False
            assert message.fan_speed == 102

    def test_set_attribute_mode_change_refreshes_temperature_limits(self) -> None:
        """Refresh mode-dependent limits before a follow-up temperature write."""
        self.device._attributes[DeviceAttributes.mode] = 2  # cool
        self.device._capabilities["temperature"] = {
            "cool": {"min": 16, "max": 30},
            "heat": {"min": 20, "max": 26},
        }
        self.device._refresh_temperature_limits()
        assert self.device.attributes[DeviceAttributes.min_temperature] == 16
        assert self.device.attributes[DeviceAttributes.max_temperature] == 30

        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.mode.value, 4)

        assert self.device.attributes[DeviceAttributes.min_temperature] == 20
        assert self.device.attributes[DeviceAttributes.max_temperature] == 26

    def test_set_attribute_same_mode_preserves_temperature_limits(self) -> None:
        """Do not refresh mode limits when the requested mode is unchanged."""
        self.device._attributes[DeviceAttributes.mode] = 2
        self.device._attributes[DeviceAttributes.min_temperature] = 17
        self.device._attributes[DeviceAttributes.max_temperature] = 28
        self.device._capabilities["temperature"] = {
            "cool": {"min": 16, "max": 30},
        }

        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.mode.value, 2)

        assert self.device.attributes[DeviceAttributes.min_temperature] == 17
        assert self.device.attributes[DeviceAttributes.max_temperature] == 28

    def test_set_mode_then_temperature_keeps_unit_on(self) -> None:
        """A mode change followed immediately by a temperature write stays on.

        set_attribute("mode") only forced power=True on the outgoing packet, so
        a rapid follow-up set_target_temperature (built from make_message_uniq_set)
        reused the stale last-confirmed power=False and turned the unit back off.
        The mode change now optimistically caches power=True + the new mode.
        https://github.com/midea-lan/midea-local/issues/495
        """
        # Start from the confirmed "off" state, as after a fresh query.
        self.device._attributes[DeviceAttributes.power] = False
        self.device._attributes[DeviceAttributes.mode] = 0
        with patch.object(self.device, "build_send") as mock_build_send:
            # 1. set HVAC mode to cool (value 2)
            self.device.set_attribute(DeviceAttributes.mode.value, 2)
            mode_message = mock_build_send.call_args[0][0]
            assert mode_message.power is True
            assert mode_message.mode == 2
            # Cache reflects the commanded state before the device responds.
            assert self.device.attributes[DeviceAttributes.power] is True
            assert self.device.attributes[DeviceAttributes.mode] == 2

            # 2. immediately set target temperature (mode=None, as the climate
            #    entity does) - must not resurrect the stale power=False.
            self.device.set_target_temperature(21, None)
            temp_message = mock_build_send.call_args[0][0]
            assert temp_message.power is True
            assert temp_message.mode == 2
            assert temp_message.target_temperature == 21

    def test_stale_mode_status_does_not_overwrite_pending_mode(self) -> None:
        """Keep the requested mode when an older status arrives first."""
        self.device._attributes[DeviceAttributes.power] = False
        self.device._attributes[DeviceAttributes.mode] = 0
        with (
            patch.object(self.device, "build_send"),
            patch(
                "midealan.devices.ac.MessageACResponse",
            ) as response,
        ):
            response.return_value.used_subprotocol = False
            response.return_value.fresh_air_power = False
            response.return_value.fresh_air_fan_speed = 0
            response.return_value.power = False
            response.return_value.mode = 0
            self.device.set_attribute(DeviceAttributes.mode.value, 2)
            self.device.process_message(b"")

        assert self.device.attributes[DeviceAttributes.power] is True
        assert self.device.attributes[DeviceAttributes.mode] == 2
        with patch.object(self.device, "build_send") as build_send:
            self.device.set_target_temperature(21, None)
            message = build_send.call_args[0][0]
        assert message.power is True
        assert message.mode == 2
        assert message.target_temperature == 21

    @pytest.mark.parametrize(
        (
            "reported_power",
            "reported_mode",
            "elapsed",
            "expected_power",
            "expected_mode",
        ),
        [
            (True, 2, 0.0, True, 2),
            (False, 0, 6.0, False, 0),
        ],
    )
    def test_pending_mode_status_confirmation_and_timeout(
        self,
        reported_power: bool,
        reported_mode: int,
        elapsed: float,
        expected_power: bool,
        expected_mode: int,
    ) -> None:
        """Confirm matching status or accept device state after timeout."""
        self.device._attributes[DeviceAttributes.power] = False
        self.device._attributes[DeviceAttributes.mode] = 0
        with (
            patch.object(self.device, "build_send"),
            patch(
                "midealan.devices.ac.MessageACResponse",
            ) as response,
        ):
            response.return_value.used_subprotocol = False
            response.return_value.fresh_air_power = False
            response.return_value.fresh_air_fan_speed = 0
            response.return_value.power = reported_power
            response.return_value.mode = reported_mode
            with patch(
                "midealan.devices.ac.time.monotonic",
                side_effect=[0.0, elapsed, elapsed],
            ):
                self.device.set_attribute(DeviceAttributes.mode.value, 2)
                self.device.process_message(b"")

        assert self.device.attributes[DeviceAttributes.power] is expected_power
        assert self.device.attributes[DeviceAttributes.mode] == expected_mode

    def test_explicit_power_off_cancels_pending_mode(self) -> None:
        """A deliberate turn-off must override the pending mode intent."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.mode.value, 2)
            assert self.device._pending_mode_state
            self.device.set_attribute(DeviceAttributes.power.value, False)
        assert not self.device._pending_mode_state

    def test_explicit_temperature_mode_replaces_pending_mode(self) -> None:
        """A temperature command with mode confirms its newer mode intent."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.mode.value, 2)
            self.device.set_target_temperature(21, 4)

        with (
            patch.object(self.device, "build_send"),
            patch(
                "midealan.devices.ac.MessageACResponse",
            ) as response,
        ):
            response.return_value.used_subprotocol = False
            response.return_value.fresh_air_power = False
            response.return_value.fresh_air_fan_speed = 0
            response.return_value.power = True
            response.return_value.mode = 4
            self.device.process_message(b"")

        assert self.device.attributes[DeviceAttributes.power] is True
        assert self.device.attributes[DeviceAttributes.mode] == 4
        assert not self.device._pending_mode_state

    @pytest.mark.parametrize("setter", ["attribute", "temperature"])
    def test_failed_mode_send_restores_pending_state(self, setter: str) -> None:
        """A synchronous enqueue failure restores cache and older pending state."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.mode.value, 2)
        previous_power = self.device.attributes[DeviceAttributes.power]
        previous_mode = self.device.attributes[DeviceAttributes.mode]
        previous_pending = self.device._pending_mode_state.copy()
        with patch.object(self.device, "build_send", side_effect=RuntimeError):
            if setter == "attribute":
                with pytest.raises(RuntimeError):
                    self.device.set_attribute(DeviceAttributes.mode.value, 4)
            else:
                with pytest.raises(RuntimeError):
                    self.device.set_target_temperature(21, 4)

        assert self.device.attributes[DeviceAttributes.power] is previous_power
        assert self.device.attributes[DeviceAttributes.mode] == previous_mode
        assert self.device._pending_mode_state == previous_pending

    def test_failed_temperature_send_without_mode_reraises(self) -> None:
        """A failed ordinary temperature write propagates without rollback."""
        with (
            patch.object(self.device, "build_send", side_effect=RuntimeError),
            pytest.raises(RuntimeError),
        ):
            self.device.set_target_temperature(21, None)

    def test_failed_older_mode_send_does_not_rollback_newer_mode(self) -> None:
        """A late failure cannot restore an overlapping newer mode command."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.mode.value, 2)
            previous = self.device._set_pending_mode_state(4)
            self.device._set_pending_mode_state(6)
            self.device._restore_pending_mode_state(previous)

        assert self.device.attributes[DeviceAttributes.power] is True
        assert self.device.attributes[DeviceAttributes.mode] == 6
        assert self.device._pending_mode_state[DeviceAttributes.mode][0] == 6

    def test_failed_power_off_restores_pending_mode_guard(self) -> None:
        """A failed power-off does not discard a pending mode command."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.mode.value, 2)
            previous = self.device._clear_pending_mode_state()
            self.device._restore_pending_mode_state(previous)

        assert self.device._pending_mode_state[DeviceAttributes.mode][0] == 2

    def test_customize_temperature_limits(self) -> None:
        """Test customize min/max temperature limits."""
        self.device.set_customize('{"min_temperature": 17, "max_temperature": 28}')
        assert self.device.attributes[DeviceAttributes.min_temperature] == 17
        assert self.device.attributes[DeviceAttributes.max_temperature] == 28

    def test_capability_temperature_limits_missing_range(self) -> None:
        """Test capability limits fall back when the mode range is absent.

        The nested ``temperature`` map may lack the entry for the current mode
        (e.g. a malformed B5 payload). The resolver must return None instead of
        raising, so the consumer keeps its own default range.
        """
        self.device._attributes[DeviceAttributes.mode] = 2  # -> "cool"
        # temperature dict is present but has no "cool" key.
        self.device._capabilities["temperature"] = {"heat": {"min": 16, "max": 30}}
        assert self.device._capability_temperature_limits() is None

    def test_capability_temperature_limits_missing_min_max(self) -> None:
        """Test capability limits return None when min/max keys are missing.

        A range entry that is a dict but lacks the ``min``/``max`` keys must not
        raise a KeyError; the resolver returns None instead.
        """
        self.device._attributes[DeviceAttributes.mode] = 2  # -> "cool"
        self.device._capabilities["temperature"] = {"cool": {"min": 16}}
        assert self.device._capability_temperature_limits() is None

    def test_refresh_temperature_limits_returns_only_changes(self) -> None:
        """Only changed min/max keys are returned, so repeat calls stay empty.

        An unrelated status frame re-evaluates the limits for every message,
        but must not carry redundant min/max entries in its update when the
        resolved values have not changed.
        """
        self.device._attributes[DeviceAttributes.mode] = 2  # -> "cool"
        self.device._capabilities["temperature"] = {"cool": {"min": 16, "max": 30}}

        # First resolution publishes both keys.
        first = self.device._refresh_temperature_limits()
        assert first == {
            DeviceAttributes.min_temperature.value: 16,
            DeviceAttributes.max_temperature.value: 30,
        }

        # A second call with identical inputs returns nothing to update.
        assert self.device._refresh_temperature_limits() == {}

        # Only the key whose value changed is republished.
        self.device._capabilities["temperature"] = {"cool": {"min": 16, "max": 31}}
        assert self.device._refresh_temperature_limits() == {
            DeviceAttributes.max_temperature.value: 31,
        }

    def test_build_query(self) -> None:
        """Test build query."""
        self.device._used_subprotocol = True
        queries = self.device.build_query()
        assert len(queries) == 3
        assert isinstance(queries[0], SubProtocolQuery)
        assert isinstance(queries[1], SubProtocolQuery)
        assert isinstance(queries[2], SubProtocolQuery)

        self.device._used_subprotocol = False
        queries = self.device.build_query()
        # The new-protocol query is now split into PropertiesDefaultQuery +
        # optional PropertiesCapsQuery/PropertiesCapsQuery1 batches. Capability
        # queries are no longer part of the recurring status cycle; they are
        # returned by build_init_query().
        assert len(queries) >= 9  # At least 9, more if capability queries added
        assert isinstance(queries[0], StateQuery)
        assert isinstance(queries[1], PropertiesDefaultQuery)
        # queries[2..N] may be PropertiesCapsQuery/...1 if capabilities exist
        # Find the index of PowerQuery to verify remaining queries
        power_idx = next(i for i, q in enumerate(queries) if isinstance(q, PowerQuery))
        assert isinstance(queries[power_idx], PowerQuery)
        assert isinstance(queries[power_idx + 1], HumidityQuery)
        assert isinstance(queries[power_idx + 2], GroupZeroQuery)
        assert isinstance(queries[power_idx + 3], GroupOneQuery)
        assert isinstance(queries[power_idx + 4], GroupTwoQuery)
        assert isinstance(queries[power_idx + 5], GroupThreeQuery)
        assert isinstance(queries[power_idx + 6], GroupSevenQuery)
        assert not any(
            isinstance(q, CapabilitiesQuery | CapabilitiesAdditionalQuery)
            for q in queries
        )

    def test_toshiba_query_reuses_ac_body_and_decoder(self) -> None:
        """Wrap the AC state query and decode C0 status through shared framing."""
        device = MideaACDevice(
            name="Toshiba AC",
            device_id=1,
            ip_address="192.0.2.1",
            port=6444,
            token="00",
            key="00",
            device_protocol=ProtocolVersion.V1,
            model="test",
            subtype=0,
            manufacturer_code="0008",
            customize="",
        )
        query = device.build_query()[0]
        assert isinstance(query, ToshibaMessageRequest)
        assert len(query.body) == 22
        assert query.body[:20] == StateQuery(0).body[:20]
        assert query.serialize()[:4] == bytes.fromhex("55aacc33")
        assert device.build_init_query() == []
        assert device.build_query_fallback() == []
        status = device.process_message(
            bytes(
                encode_toshiba_frame(
                    DeviceType.AC,
                    MessageType.query,
                    TOSHIBA_AC_C0_BODY,
                ),
            ),
        )
        assert status[DeviceAttributes.power] is True
        assert status[DeviceAttributes.mode] == 2
        assert status[DeviceAttributes.target_temperature] == 24.0
        assert status[DeviceAttributes.fan_speed] == 0
        assert status[DeviceAttributes.indoor_temperature] == 23.5
        assert status[DeviceAttributes.outdoor_temperature] == 15.3
        assert status[DeviceAttributes.indoor_humidity] == 55
        assert status[DeviceAttributes.swing_horizontal] is True
        assert status[DeviceAttributes.swing_vertical] is True
        assert status[DeviceAttributes.eco_mode] is True
        assert status[DeviceAttributes.dry] is True
        assert status[DeviceAttributes.power_on_timer] == 90
        assert status[DeviceAttributes.power_off_timer] == 135
        assert device._is_query_response_valid(MessageQueryAppliance(DeviceType.AC))
        with (
            patch.object(device, "build_send") as send,
            pytest.raises(ValueError, match="hardware verification"),
        ):
            device.set_attribute(DeviceAttributes.power, True)
        send.assert_not_called()

        with pytest.raises(ValueError, match="hardware verification"):
            device.set_countdown_timer(DeviceAttributes.power_on_timer, 30)
        with pytest.raises(ValueError, match="hardware verification"):
            device.set_target_temperature(24, None)
        with pytest.raises(ValueError, match="hardware verification"):
            device.set_swing(True, False)

    @pytest.mark.parametrize(
        ("frame_type", "body_type"),
        [
            (MessageType.query, ListTypes.C0),
            (MessageType.set, ListTypes.C0),
            (MessageType.notify2, ListTypes.D0),
        ],
    )
    def test_toshiba_base_status_frames(
        self,
        frame_type: MessageType,
        body_type: ListTypes,
    ) -> None:
        """Decode the C0 query/set replies and D0 notification layout."""
        body = bytearray(TOSHIBA_AC_C0_BODY)
        body[0] = body_type
        frame = encode_toshiba_frame(DeviceType.AC, frame_type, body)
        status = self.device.process_message(bytes(frame))
        assert status[DeviceAttributes.mode] == 2
        assert status[DeviceAttributes.target_temperature] == 24.0
        assert status[DeviceAttributes.indoor_temperature] == 23.5

    def test_toshiba_temperature_and_energy_notifications(self) -> None:
        """Decode A1 temperatures and the v30 long A0 energy report."""
        temperatures = bytearray(19)
        temperatures[0] = ListTypes.A1
        temperatures[13] = 0x60
        temperatures[14] = 0x50
        temperatures[18] = 0x35
        frame = encode_toshiba_frame(
            DeviceType.AC,
            MessageType.notify1,
            temperatures,
        )
        assert self.device.process_message(bytes(frame)) == {
            DeviceAttributes.indoor_temperature: 23.0,
            DeviceAttributes.outdoor_temperature: 15.0,
        }

        temperatures[13] = 0
        temperatures[14] = 0xFF
        frame = encode_toshiba_frame(
            DeviceType.AC,
            MessageType.notify1,
            temperatures,
        )
        assert self.device.process_message(bytes(frame)) == {}
        query = self.device.build_toshiba_query()[0]
        assert self.device._is_query_response_valid(query) is True

        frame = encode_toshiba_frame(
            DeviceType.AC,
            MessageType.notify1,
            _toshiba_ac_energy_body(),
        )
        assert self.device.process_message(bytes(frame)) == {
            DeviceAttributes.total_energy_consumption: 123.45,
            DeviceAttributes.realtime_power: 6.78,
        }

    def test_toshiba_base_negative_temperature_decimal(self) -> None:
        """Apply the positive decimal nibble to a negative C0 base value."""
        body = bytearray(TOSHIBA_AC_C0_BODY)
        body[13] = 45
        body[14] = 49
        body[15] = 0x33
        frame = encode_toshiba_frame(DeviceType.AC, MessageType.query, body)
        status = self.device.process_message(bytes(frame))
        assert status[DeviceAttributes.indoor_temperature] == pytest.approx(-2.2)
        assert status[DeviceAttributes.outdoor_temperature] == pytest.approx(-0.2)

    def test_toshiba_base_unavailable_temperature_and_disabled_timers(self) -> None:
        """Publish unavailable temperatures and disarmed timers explicitly."""
        body = bytearray(TOSHIBA_AC_C0_BODY)
        body[5] = 1
        body[7] = 2
        body[13] = 0xFF
        body[14] = 0xFF
        frame = encode_toshiba_frame(DeviceType.AC, MessageType.query, body)
        status = self.device.process_message(bytes(frame))
        assert status[DeviceAttributes.indoor_temperature] is None
        assert status[DeviceAttributes.outdoor_temperature] is None
        assert status[DeviceAttributes.power_on_timer] == 0
        assert status[DeviceAttributes.power_off_timer] == 0

    @pytest.mark.parametrize(
        ("raw_swing", "horizontal", "vertical"),
        [(0x01, True, False), (0x10, False, True)],
    )
    def test_toshiba_swing_nibbles(
        self,
        raw_swing: int,
        horizontal: bool,
        vertical: bool,
    ) -> None:
        """Keep Toshiba horizontal and vertical swing nibbles distinct."""
        body = bytearray(TOSHIBA_AC_C0_BODY)
        body[11] = raw_swing
        frame = encode_toshiba_frame(DeviceType.AC, MessageType.query, body)
        status = self.device.process_message(bytes(frame))
        assert status[DeviceAttributes.swing_horizontal] is horizontal
        assert status[DeviceAttributes.swing_vertical] is vertical

    def test_toshiba_power_off_clears_derived_ac_state(self) -> None:
        """Clear display and indirect wind when Toshiba C0 reports power off."""
        self.device._attributes[DeviceAttributes.screen_display] = True
        self.device._attributes[DeviceAttributes.indirect_wind] = True
        body = bytearray(TOSHIBA_AC_C0_BODY)
        body[1] = 0
        body[11] = 0
        frame = encode_toshiba_frame(DeviceType.AC, MessageType.query, body)
        status = self.device.process_message(bytes(frame))
        assert status[DeviceAttributes.power] is False
        assert status[DeviceAttributes.screen_display] is False
        assert status[DeviceAttributes.indirect_wind] is False
        assert self.device.attributes[DeviceAttributes.screen_display] is False
        assert self.device.attributes[DeviceAttributes.indirect_wind] is False

    def test_build_query_fallback_uses_bb_family(self) -> None:
        """A silent B5 family is followed by the BB subprotocol family."""
        self.device._message_protocol_version = 8
        fallback = self.device.build_query_fallback()
        assert isinstance(fallback[0], ToshibaMessageRequest)
        assert [type(q) for q in fallback[1:]] == [
            SubProtocolQuery10,
            SubProtocolQuery11,
            SubProtocolQuery30,
        ]
        stages = self.device.build_query_fallback_stages()
        assert len(stages) == 2
        assert isinstance(stages[0][0], ToshibaMessageRequest)
        assert [type(q) for q in stages[1]] == [
            SubProtocolQuery10,
            SubProtocolQuery11,
            SubProtocolQuery30,
        ]

        self.device._used_subprotocol = True
        assert self.device.build_query_fallback() == []
        assert self.device.build_query_fallback_stages() == []
        assert [type(q) for q in self.device.build_query()] == [
            SubProtocolQuery10,
            SubProtocolQuery11,
            SubProtocolQuery30,
        ]

    def test_toshiba_fallback_requires_a_supported_valid_status(self) -> None:
        """Select Toshiba fallback only after a valid AC body is decoded."""
        fallback = self.device.build_query_fallback()[0]
        assert isinstance(fallback, ToshibaMessageRequest)

        invalid = encode_toshiba_frame(
            DeviceType.AC,
            MessageType.query,
            TOSHIBA_AC_C0_BODY,
        )
        invalid[-1] ^= 1
        assert self.device.process_message(bytes(invalid)) == {}
        assert self.device._is_query_response_valid(fallback) is False
        assert self.device.toshiba_protocol is False

        wrong_type = encode_toshiba_frame(
            DeviceType.BF,
            MessageType.query,
            TOSHIBA_AC_C0_BODY,
        )
        assert self.device.process_message(bytes(wrong_type)) == {}
        assert self.device.toshiba_protocol is False

        for unsupported_body in (
            b"\xff",
            bytes.fromhex("b1010100"),
            bytes.fromhex("b1010100000101"),
        ):
            unsupported = encode_toshiba_frame(
                DeviceType.AC,
                MessageType.query,
                unsupported_body,
            )
            assert self.device.process_message(bytes(unsupported)) == {}
            assert self.device.toshiba_protocol is False

        valid = encode_toshiba_frame(
            DeviceType.AC,
            MessageType.query,
            TOSHIBA_AC_C0_BODY,
        )
        assert self.device.process_message(bytes(valid))[DeviceAttributes.power] is True
        assert self.device._is_query_response_valid(fallback) is True
        assert self.device.toshiba_protocol is True

    @pytest.mark.parametrize(
        ("frame_type", "body", "accepted"),
        [
            (MessageType.query, bytes([ListTypes.B5]), False),
            (MessageType.notify1, _toshiba_ac_energy_body(), True),
            (
                MessageType.notify2,
                bytes([ListTypes.D0]) + TOSHIBA_AC_C0_BODY[1:],
                True,
            ),
            (MessageType.notify2, _toshiba_ac_energy_body(), False),
        ],
    )
    def test_toshiba_frame_body_combinations(
        self,
        frame_type: MessageType,
        body: bytes,
        accepted: bool,
    ) -> None:
        """Accept only frame/body combinations documented by Toshiba Lua."""
        frame = encode_toshiba_frame(DeviceType.AC, frame_type, body)
        status = self.device.process_message(bytes(frame))
        assert bool(status) is accepted

    @pytest.mark.parametrize(
        ("frame_type", "body"),
        [
            (MessageType.query, b""),
            (MessageType.query, TOSHIBA_AC_C0_BODY[:-1]),
            (MessageType.notify1, _toshiba_ac_energy_body()[:-1]),
            (MessageType.notify1, bytes([ListTypes.A1]) + bytes(17)),
            (
                MessageType.notify2,
                bytes([ListTypes.D0]) + TOSHIBA_AC_C0_BODY[1:-1],
            ),
        ],
    )
    def test_toshiba_rejects_incomplete_status_bodies(
        self,
        frame_type: MessageType,
        body: bytes,
    ) -> None:
        """Reject empty or truncated Toshiba AC bodies."""
        frame = encode_toshiba_frame(DeviceType.AC, frame_type, body)
        assert self.device.process_message(bytes(frame)) == {}

    def test_explicit_non_toshiba_identity_skips_toshiba_fallback(self) -> None:
        """Do not probe Toshiba framing for a known different manufacturer."""
        device = MideaACDevice(
            name="Other AC",
            device_id=2,
            ip_address="192.0.2.2",
            port=6444,
            token="00",
            key="00",
            device_protocol=ProtocolVersion.V1,
            model="test",
            subtype=0,
            manufacturer_code="1234",
            customize="",
        )
        assert not any(
            isinstance(query, ToshibaMessageRequest)
            for query in device.build_query_fallback()
        )

    def test_query_probe_hooks_validate_bb_and_defer_b5(self) -> None:
        """BB replies are validated and timed-out B5 probes get a cooldown."""
        self.device._message_protocol_version = 8
        bb_query = SubProtocolQuery10(8)
        assert self.device._is_query_response_valid(bb_query) is False
        self.device._used_subprotocol = True
        assert self.device._is_query_response_valid(bb_query) is True
        assert self.device._is_query_response_valid(CapabilitiesQuery(8)) is True
        assert self.device._should_defer_query(CapabilitiesQuery(8)) is True
        assert self.device._should_defer_query(bb_query) is False

        self.device._used_subprotocol = False
        with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
            self.device._defer_query(CapabilitiesQuery(8))
            assert self.device.build_init_query() == []
        with patch(
            "midealan.devices.ac.time.monotonic",
            return_value=100.0 + CAPABILITY_QUERY_RETRY_INTERVAL,
        ):
            assert [type(q) for q in self.device.build_init_query()] == [
                CapabilitiesQuery,
            ]
            retry_at = self.device._capability_query_retry_at
            assert retry_at == 100.0 + 2 * CAPABILITY_QUERY_RETRY_INTERVAL
            assert self.device.build_init_query() == []

        self.device._capability_query = False
        self.device._capability_addition_query = True
        with patch("midealan.devices.ac.time.monotonic", return_value=200.0):
            self.device._defer_query(CapabilitiesAdditionalQuery(8))
            assert self.device.build_init_query() == []
        with patch(
            "midealan.devices.ac.time.monotonic",
            return_value=200.0 + CAPABILITY_QUERY_RETRY_INTERVAL,
        ):
            assert [type(q) for q in self.device.build_init_query()] == [
                CapabilitiesAdditionalQuery,
            ]
            assert self.device.build_init_query() == []

        self.device._defer_query(object())

    def test_bb_fallback_replies_select_and_parse_bb_family(self) -> None:
        """Captured BB-only replies select the fallback family and parse status."""
        device = self._make_device("223J6397", 1)
        device._message_protocol_version = 8

        indoor = device.process_message(bytes.fromhex(_BB_QUERY_10_REPLY))
        basic = device.process_message(bytes.fromhex(_BB_QUERY_11_REPLY))
        outdoor = device.process_message(bytes.fromhex(_BB_QUERY_30_REPLY))

        assert indoor[DeviceAttributes.indoor_temperature] == 29.5
        assert indoor[DeviceAttributes.indoor_humidity] == 53
        assert basic[DeviceAttributes.mode] == 1
        assert basic[DeviceAttributes.target_temperature] == 25.5
        assert basic[DeviceAttributes.fan_speed] == 102
        assert not basic[DeviceAttributes.power]
        assert outdoor[DeviceAttributes.outdoor_temperature] == 25.5
        assert device._used_subprotocol is True
        assert device.build_query_fallback() == []

    def test_build_init_query_capability_lifecycle(self) -> None:
        """Test build_init_query arms/clears the one-shot B5 capability probes."""
        self.device._used_subprotocol = False
        # Basic query is armed at construction; additional is not yet.
        assert self.device._capability_query is True
        assert self.device._capability_addition_query is False
        init = self.device.build_init_query()
        assert len(init) == 1
        assert isinstance(init[0], CapabilitiesQuery)
        assert not isinstance(init[0], CapabilitiesAdditionalQuery)

        # After the basic reply advertises a second frame, only the additional
        # query is due.
        self.device._capability_query = False
        self.device._capability_addition_query = True
        init = self.device.build_init_query()
        assert len(init) == 1
        assert isinstance(init[0], CapabilitiesAdditionalQuery)

        # Once both are resolved, no capability query is sent.
        self.device._capability_addition_query = False
        assert self.device.build_init_query() == []

        # Subprotocol (BB) devices never use B5 capability probes.
        self.device._used_subprotocol = True
        self.device._capability_query = True
        self.device._capability_addition_query = True
        assert self.device.build_init_query() == []

    def test_build_query_omits_optional_tags_until_capability_confirmed(self) -> None:
        """Test optional tags stay out of the B1 query until capabilities confirm them.

        Before any B5 capabilities response is seen, `_capabilities` is empty, so
        the query built for the device must not ask for rate_select or self_clean.
        With the new split query structure, these would only appear in
        PropertiesCapsQuery batches, not in PropertiesDefaultQuery.
        """
        self.device._used_subprotocol = False
        assert self.device.capabilities == {}
        queries = self.device.build_query()
        # Should only have PropertiesDefaultQuery, no PropertiesCapsQuery batches
        caps_queries = [
            q
            for q in queries
            if isinstance(
                q,
                (PropertiesCapsQuery, PropertiesCapsQuery1),
            )
        ]
        # With empty capabilities, no capability queries should be generated
        assert len(caps_queries) == 0

        self.device._capabilities["rate_select"] = True
        self.device._capabilities["self_clean"] = True
        queries = self.device.build_query()
        # Now should have at least one capability query
        caps_queries = [
            q
            for q in queries
            if isinstance(
                q,
                (PropertiesCapsQuery, PropertiesCapsQuery1),
            )
        ]
        assert len(caps_queries) >= 1
        # Check that rate_select and self_clean appear in at least one caps query
        all_caps_bodies = b"".join(q._body for q in caps_queries)
        assert CapabilityTag.rate_select in all_caps_bodies
        assert CapabilityTag.self_clean in all_caps_bodies

    def test_customize_capabilities_override_query_and_property(self) -> None:
        """Test a customize capabilities entry forces an optional tag on.

        A user can enable a feature the B5 query never advertised; the merged
        capabilities property and the B1 query both reflect the override.
        """
        self.device._used_subprotocol = False
        self.device.set_customize('{"capabilities": {"self_clean": true}}')
        assert self.device.capabilities["self_clean"] is True
        queries = self.device.build_query()
        # Should have at least one capability query with self_clean
        caps_queries = [
            q
            for q in queries
            if isinstance(
                q,
                (PropertiesCapsQuery, PropertiesCapsQuery1),
            )
        ]
        assert len(caps_queries) >= 1
        all_caps_bodies = b"".join(q._body for q in caps_queries)
        assert CapabilityTag.self_clean in all_caps_bodies

    def test_customize_capabilities_disable_overrides_reported_value(self) -> None:
        """Test a customize false value overrides a B5-reported capability."""
        self.device._used_subprotocol = False
        self.device._capabilities["rate_select"] = 2
        self.device.set_customize('{"capabilities": {"rate_select": false}}')
        assert self.device.capabilities["rate_select"] is False
        queries = self.device.build_query()
        # Should not have rate_select in any capability query
        caps_queries = [
            q
            for q in queries
            if isinstance(
                q,
                (PropertiesCapsQuery, PropertiesCapsQuery1),
            )
        ]
        if caps_queries:
            all_caps_bodies = b"".join(q._body for q in caps_queries)
            assert CapabilityTag.rate_select not in all_caps_bodies

    def test_customize_capabilities_reset_when_absent(self) -> None:
        """Test customize capabilities clear when a later customize omits them."""
        self.device.set_customize('{"capabilities": {"self_clean": true}}')
        assert self.device._customize_capabilities == {"self_clean": True}
        self.device.set_customize('{"temperature_step": 1}')
        assert self.device._customize_capabilities == {}

    def test_customize_capabilities_ignores_non_dict(self) -> None:
        """Test a non-dict capabilities value is ignored, not applied."""
        self.device.set_customize('{"capabilities": "self_clean"}')
        assert self.device._customize_capabilities == {}

    def test_customize_capabilities_override_priority(self) -> None:
        """Test customize override wins when both B5 and customize set the same key.

        When _capabilities and _customize_capabilities both have a key, the
        merged capabilities property must return the customize value (higher
        priority), ensuring users can correct wrong B5 reports.
        """
        self.device._capabilities["rate_select"] = 1
        self.device._capabilities["self_clean"] = False
        self.device.set_customize(
            '{"capabilities": {"rate_select": 2, "self_clean": true}}',
        )
        merged = self.device.capabilities
        assert merged["rate_select"] == 2  # customize wins over B5 value 1
        assert merged["self_clean"] is True  # customize wins over B5 value False

    def test_customize_capabilities_publishes_event_on_enable(self) -> None:
        """Test set_customize emits a capabilities event when enabling an override.

        When set_customize applies a capability override, it must notify listeners
        (e.g., Home Assistant) via update_all so they see the merged capabilities
        immediately, not after the next B5 query (which is one-shot).
        """
        with patch.object(self.device, "update_all") as update_all_mock:
            self.device.set_customize('{"capabilities": {"self_clean": true}}')
            # Verify update_all was called with the merged capabilities dict
            calls = [call.args[0] for call in update_all_mock.call_args_list]
            # Should have at least one call with capabilities key
            capabilities_updates = [c for c in calls if "capabilities" in c]
            assert len(capabilities_updates) > 0
            # The published capabilities should include the override
            published_caps = capabilities_updates[-1]["capabilities"]
            assert published_caps["self_clean"] is True

    def test_customize_capabilities_publishes_event_on_clear(self) -> None:
        """Test set_customize emits a capabilities event when clearing overrides.

        When set_customize is called with no capabilities key (or empty customize),
        it resets _customize_capabilities to {}. This must still publish the merged
        capabilities so listeners know the overrides are gone and the effective map
        has reverted to B5-only values.
        """
        # First set an override
        self.device.set_customize('{"capabilities": {"rate_select": 3}}')
        assert self.device._customize_capabilities == {"rate_select": 3}
        # Now clear it by calling set_customize with no capabilities key
        with patch.object(self.device, "update_all") as update_all_mock:
            self.device.set_customize('{"temperature_step": 1}')
            # Verify update_all was called with capabilities
            calls = [call.args[0] for call in update_all_mock.call_args_list]
            capabilities_updates = [c for c in calls if "capabilities" in c]
            assert len(capabilities_updates) > 0
            # The published capabilities should not have rate_select override
            published_caps = capabilities_updates[-1]["capabilities"]
            assert "rate_select" not in published_caps or not published_caps.get(
                "rate_select",
            )

    def test_bb_model_builds_distinct_queries_and_attributes(self) -> None:
        """Test verified BB model starts with independent BB queries."""
        device = self._make_device("23096633", 1)

        queries = device.build_query()

        assert [type(query) for query in queries] == [
            SubProtocolQuery10,
            SubProtocolQuery11,
            SubProtocolQuery30,
        ]
        assert DeviceAttributes.compressor_frequency in device.attributes
        assert DeviceAttributes.target_compressor_frequency in device.attributes
        assert DeviceAttributes.fresh_air_exhaust_power in device.attributes
        assert device.fresh_air_fan_speeds == [
            "off",
            "low",
            "medium",
            "high",
            "full",
        ]
        assert device.fresh_air_exhaust_fan_speeds == [
            "off",
            "silent",
            "high",
            "full",
        ]

    def test_standard_bb_fresh_air_model_uses_regular_queries(self) -> None:
        """Use X11 status for the exact central fresh-air model, not X12."""
        device = self._make_device("22396713", 1)

        assert [type(query) for query in device.build_query()] == [
            SubProtocolQuery10,
            SubProtocolQuery11,
            SubProtocolQuery30,
        ]

    @pytest.mark.parametrize(("mode", "speed"), [(0, 20), (1, 80)])
    def test_process_standard_bb_fresh_air(
        self,
        mode: int,
        speed: int,
    ) -> None:
        """Publish the exact Lua's X11 fresh-air mode and speed fields."""
        device = self._make_device("22396713", 1)
        body = bytearray(30)
        body[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
        body[21] = mode
        body[22] = speed

        status = device.process_message(self._response(body))

        assert status[DeviceAttributes.fresh_air_power] is bool(mode)
        assert status[DeviceAttributes.fresh_air_fan_speed] == speed
        assert status[DeviceAttributes.fresh_air_mode] == ("high" if mode else "off")

    def test_standard_bb_fresh_air_is_exact_model_gated(self) -> None:
        """Do not decode the model-specific X11 offsets for nearby identities."""
        device = self._make_device("22396717", 1)
        body = bytearray(30)
        body[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
        body[21:23] = bytes((1, 80))

        status = device.process_message(self._response(body))

        assert DeviceAttributes.fresh_air_power not in status
        assert DeviceAttributes.fresh_air_fan_speed not in status

    @pytest.mark.parametrize(
        ("model", "subtype"),
        [("unknown", 1), ("23096633", 8), ("22390001", 1)],
    )
    def test_model_attribute_gating(self, model: str, subtype: int) -> None:
        """Test BB fresh-air commands require an exact model/subtype pair."""
        device = self._make_device(model, subtype)

        assert DeviceAttributes.fresh_air_exhaust_power not in device.attributes
        queries = device.build_query()
        assert isinstance(queries[0], StateQuery)
        assert not any(
            isinstance(
                query,
                SubProtocolQuery10 | SubProtocolQuery11 | SubProtocolQuery30,
            )
            for query in queries
        )
        with patch.object(device, "build_send") as build_send:
            device.set_attribute(
                DeviceAttributes.fresh_air_exhaust_power,
                True,
            )
            build_send.assert_not_called()

    @pytest.mark.parametrize(
        ("model", "subtype"),
        [
            ("00000Q11", 0),
            ("00000Q11", 44204),
            ("00000Q11", 8),
            ("00000Q13", 0),
            ("00000Q1F", 8),
            ("20601026", 1),
            ("unknown", 1),
        ],
    )
    def test_group5_attributes_are_optional_for_all_models(
        self,
        model: str,
        subtype: int,
    ) -> None:
        """Offer diagnostics without requiring an exact model/subtype pair."""
        device = self._make_device(model, subtype)

        for attr in (
            DeviceAttributes.defrost_phase,
            DeviceAttributes.compressor_cumulative_hours,
            DeviceAttributes.outdoor_fan_target_speed,
            DeviceAttributes.compressor_current_runtime,
        ):
            assert device.attributes[attr] is None

        frame = bytes.fromhex(
            "aa20ac00000000000203c1210145004aae356400000000501a1200cc9c0001820f",
        )
        report = device.process_message(frame)
        assert report[DeviceAttributes.defrost_phase] == "inactive"
        assert report[DeviceAttributes.compressor_cumulative_hours] == 4634
        assert report[DeviceAttributes.outdoor_fan_target_speed] == 800
        assert report[DeviceAttributes.compressor_current_runtime] == 5120

    @pytest.mark.parametrize(
        ("decimal", "expected_temperature"),
        [(0x03, 23.3), (0x08, 23.8)],
    )
    def test_220f4047_c0_temperature_uses_model_specific_encoding(
        self,
        decimal: int,
        expected_temperature: float,
    ) -> None:
        """Decode the C0 temperatures reported by model 220F4047 subtype 8."""
        device = self._make_device("220F4047", 8)
        body = bytearray(MODEL_220F4047_C0_BODY)
        body[15] = decimal

        status = device.process_message(self._response(body))

        assert status[DeviceAttributes.indoor_temperature.value] == expected_temperature
        assert status[DeviceAttributes.outdoor_temperature.value] is None

    @pytest.mark.parametrize(
        ("model", "subtype"),
        [("220F4047", 1), ("other", 8)],
    )
    def test_220f4047_c0_temperature_encoding_is_exactly_gated(
        self,
        model: str,
        subtype: int,
    ) -> None:
        """Keep the standard C0 decoder for every other model/subtype pair."""
        device = self._make_device(model, subtype)

        status = device.process_message(
            self._response(bytearray(MODEL_220F4047_C0_BODY)),
        )

        assert status[DeviceAttributes.indoor_temperature.value] == -2.3
        assert status[DeviceAttributes.outdoor_temperature.value] == -9.0

    def test_c0_temperature_fix_keeps_non_placeholder_outdoor_temperature(
        self,
    ) -> None:
        """Keep the parsed outdoor temperature when it is not a placeholder."""
        device = self._make_device("220F4047", 8)
        body = bytearray(MODEL_220F4047_C0_BODY)
        body[12] = 0x50

        status = device.process_message(self._response(body))

        assert status[DeviceAttributes.indoor_temperature.value] == 23.3
        assert status[DeviceAttributes.outdoor_temperature.value] == 15.0

    def test_c0_temperature_fix_ignores_short_body(self) -> None:
        """Ignore malformed C0 bodies before reading temperature indexes."""
        device = self._make_device("220F4047", 8)
        message = SimpleNamespace(
            body_type=ListTypes.C0,
            body=bytearray(12),
            indoor_temperature="unchanged",
            outdoor_temperature="unchanged",
        )

        device._fix_c0_temperature(cast("MessageACResponse", message))

        assert message.indoor_temperature == "unchanged"
        assert message.outdoor_temperature == "unchanged"

    def test_actual_frequency_only_model_gating(self) -> None:
        """Test the naturally detected BB model exposes only actual frequency."""
        actual_only = self._make_device("23096725", 1)

        assert DeviceAttributes.compressor_frequency in actual_only.attributes
        assert DeviceAttributes.target_compressor_frequency in actual_only.attributes

    def test_process_bb_airflow_and_frequency(self) -> None:
        """Test verified BB model publishes airflow and compressor frequency."""
        device = self._make_device("23096633", 1)
        basic_body = bytearray(56)
        basic_body[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic_body[51] = 0x01
        basic_body[52] = 60
        basic_body[53] = 100
        outdoor_body = bytearray(24)
        outdoor_body[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x30])
        outdoor_body[16] = 49
        outdoor_body[17] = 47

        airflow = device.process_message(self._response(basic_body))
        frequency = device.process_message(self._response(outdoor_body))

        assert airflow[DeviceAttributes.fresh_air_power] is True
        assert airflow[DeviceAttributes.fresh_air_fan_speed] == 60
        assert airflow[DeviceAttributes.fresh_air_mode] == "medium"
        assert airflow[DeviceAttributes.fresh_air_exhaust_power] is False
        assert airflow[DeviceAttributes.fresh_air_exhaust_speed] == 100
        assert airflow[DeviceAttributes.fresh_air_exhaust_mode] == "off"
        assert frequency[DeviceAttributes.compressor_frequency] == 47
        assert frequency[DeviceAttributes.target_compressor_frequency] == 49

    def test_bb_wired_follow_me_leaves_indoor_readings_unchanged(self) -> None:
        """Use the wired status bit without changing normal X10 telemetry."""
        device = self._make_device("23096633", 1)
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        indoor = bytearray(115)
        indoor[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x10])
        indoor[13:15] = (1700).to_bytes(2, "little")
        indoor[36] = 35
        assert device.attributes[DeviceAttributes.follow_me] is None
        basic[10] = 0x40
        status = device.process_message(self._response(basic))
        assert status[DeviceAttributes.follow_me] is True
        status = device.process_message(self._response(indoor))
        assert status[DeviceAttributes.indoor_temperature] == 17.0
        assert status[DeviceAttributes.indoor_humidity] == 35
        assert DeviceAttributes.follow_me not in status

        basic[10] = 0
        basic[14] = 0x80  # Different field on non-wired models.
        status = device.process_message(self._response(basic))
        assert status[DeviceAttributes.follow_me] is False
        indoor[13:15] = (3150).to_bytes(2, "little")
        indoor[36] = 38
        status = device.process_message(self._response(indoor))
        assert status[DeviceAttributes.indoor_temperature] == 31.5
        assert status[DeviceAttributes.indoor_humidity] == 38
        assert DeviceAttributes.follow_me not in status
        c0 = bytearray(MODEL_220F4047_C0_BODY)
        c0[8] = 0x80
        assert DeviceAttributes.follow_me not in device.process_message(
            self._response(c0),
        )

        for model, subtype in (("23096633", 8), ("23096725", 1)):
            other = self._make_device(model, subtype)
            status = other.process_message(self._response(basic))
            assert status[DeviceAttributes.follow_me] is True

    @pytest.mark.parametrize(
        ("enabled", "trailer"),
        [(False, "dae14c"), (True, "caf03d")],
    )
    def test_bb_wired_follow_me_uses_vendor_single_control(
        self,
        enabled: bool,
        trailer: str,
    ) -> None:
        """Send the Lua C0/02 command without a speculative state change."""
        device = self._make_device("23096633", 1)
        with patch.object(device, "build_send") as send:
            device.set_attribute(DeviceAttributes.follow_me, enabled)
        send.assert_called_once()
        command = send.call_args.args[0]
        assert isinstance(command, SubProtocolWiredFollowMeSet)
        # Body from the vendor Lua's single_control and follow_body_sense_enable.
        expected = (
            "aa6800ffffc0000101000000000000000001c0025410"
            + ("10" if enabled else "00")
            + "00" * 78
            + trailer
        )
        assert command.body == bytearray.fromhex(expected)
        assert device.attributes[DeviceAttributes.follow_me] is None

    def test_bb_wired_follow_me_survives_a_target_temperature_write(self) -> None:
        """Keep follow_body_sense in the model's regular BB full-state writes."""
        device = self._make_bb_legacy_device("23096633", 1)
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[10] = 0x40
        device.process_message(self._response(basic))
        with patch.object(device, "build_send") as send:
            device.set_target_temperature(21, mode=None)
        command = send.call_args.args[0]
        assert isinstance(command, MessageSubProtocolSet)
        assert command.body[10] == 0x40
        assert command.body[14] == 0x32

    def test_bb_full_write_preserves_bus_new_wind_and_remove_odor(self) -> None:
        """Preserve bus-shared new_wind_machine and fresh_air_remove_odor bits."""
        device = self._make_device("22397077", 1)
        x11 = bytearray(90)
        x11[:6] = bytearray([0xBB, 0x60, 0x00, 0xFF, 0xFF, 0x11])
        x11[6 + 4] = 0x08  # new_wind_machine on
        x11[6 + 36] = 0x80  # fresh_air_remove_odor on
        device.process_message(self._response(x11))

        # Unrelated BB status group (X10) must not clear cached aux flags.
        x10 = bytearray(90)
        x10[:6] = bytearray([0xBB, 0x78, 0x00, 0xFF, 0xFF, 0x10])
        device.process_message(self._response(x10))

        with patch.object(device, "build_send") as send:
            device.set_attribute(DeviceAttributes.power, False)
        command = send.call_args.args[0]
        assert isinstance(command, MessageSubProtocolSet)
        assert command.body[10] == 0x08
        assert command.body[42] == 0x88

    def test_standard_bb_fresh_air_write_uses_latest_aux_flags(self) -> None:
        """Keep shared flags across short reports until X20 explicitly clears them."""
        device = self._make_device("22396713", 1)
        body = bytearray(6 + 38)
        body[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
        body[10] = 0x08
        body[42] = 0x80
        device.process_message(self._response(body))

        # In a short X20 the last byte is the trailer, not remove-odor state.
        body[5] = ListTypes.X20
        body[10] = 0x09
        body[42] = 0
        device.process_message(self._response(body[:-1]))
        command = device.make_standard_bb_fresh_air_set(
            DeviceAttributes.fresh_air_mode,
            "high",
        )
        assert command.body[10] == 0x09
        assert command.body[21:23] == bytes((1, 80))
        assert command.body[42] == 0x88

        body[10] = 0
        device.process_message(self._response(body))
        command = device.make_subprotocol_message_set()
        assert command.body[10] == 0
        assert command.body[42] == 0x08

    def test_bb_wired_follow_me_toggle_keeps_other_byte4_flags(self) -> None:
        """Turning wired follow_me off must not clear bus-shared byte-4 bits."""
        device = self._make_device("23096633", 1)
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[10] = 0x48  # follow_body_sense (0x40) | new_wind_machine (0x08)
        device.process_message(self._response(basic))

        def confirm_send(
            _device: MideaDevice,
            _cmd: object,
            _query: bool = False,
            on_sent: Callable[[], None] | None = None,
        ) -> None:
            if on_sent is not None:
                on_sent()

        with (
            patch.object(
                MideaDevice,
                "build_send",
                autospec=True,
                side_effect=confirm_send,
            ),
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.follow_me, False)
            command = device.make_subprotocol_message_set()
            assert command.body[10] == 0x08

    @pytest.mark.parametrize("enabled", [False, True])
    def test_bb_wired_follow_me_pending_write_survives_stale_report(
        self,
        enabled: bool,
    ) -> None:
        """Do not echo an old value into a BB full write after a toggle."""
        device = self._make_bb_legacy_device("23096633", 1)
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[10] = 0 if enabled else 0x40
        device.process_message(self._response(basic))

        def confirm_send(
            _device: MideaDevice,
            _cmd: object,
            _query: bool = False,
            on_sent: Callable[[], None] | None = None,
        ) -> None:
            if on_sent is not None:
                on_sent()

        with (
            patch.object(
                MideaDevice,
                "build_send",
                autospec=True,
                side_effect=confirm_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.follow_me, enabled)
            assert device.attributes[DeviceAttributes.follow_me] is not enabled
            device.process_message(self._response(basic))
            device.set_target_temperature(21, mode=None)

        assert bool(send.call_args.args[1].body[10] & 0x40) is enabled
        basic[10] = 0x40 if enabled else 0
        device.process_message(self._response(basic))
        assert device.attributes[DeviceAttributes.follow_me] is enabled
        assert not device._bb_wired_follow_me.entries

    def test_bb_wired_follow_me_pending_write_expires_without_confirmation(
        self,
    ) -> None:
        """Fall back to the reported state if the requested value never arrives."""
        device = self._make_bb_legacy_device("23096633", 1)
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        device.process_message(self._response(basic))

        def confirm_send(
            _device: MideaDevice,
            _cmd: object,
            _query: bool = False,
            on_sent: Callable[[], None] | None = None,
        ) -> None:
            if on_sent is not None:
                on_sent()

        with (
            patch.object(
                MideaDevice,
                "build_send",
                autospec=True,
                side_effect=confirm_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.follow_me, True)
            device.set_target_temperature(21, mode=None)
            assert isinstance(send.call_args.args[1], MessageSubProtocolSet)
            assert send.call_args.args[1].body[10] & 0x40

        assert device.attributes[DeviceAttributes.follow_me] is False
        with patch("midealan.devices.ac.time.monotonic", return_value=106.0):
            assert not device.make_subprotocol_message_set().body[10] & 0x40
            non_matching = bytearray(75)
            non_matching[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            non_matching[10] = 0
            device.process_message(self._response(non_matching))
            assert not device._bb_wired_follow_me.entries

    @pytest.mark.parametrize("group", [0x11, 0x20, 0xF1])
    def test_bb_wired_follow_me_status_requires_complete_payload(
        self,
        group: int,
    ) -> None:
        """Accept complete notifications without treating the trailer as data."""
        body = bytearray(23)
        body[:6] = bytearray([0xBB, 0, 0, 0, 0, group])
        body[10] = 0x40
        device = self._make_device("23096633", 1)
        status = device.process_message(self._response(body[:22], message_type=5))
        assert DeviceAttributes.follow_me not in status
        status = device.process_message(self._response(body, message_type=5))
        assert status[DeviceAttributes.follow_me] is True

        if group == 0xF1:
            assert DeviceAttributes.mode not in status
            assert DeviceAttributes.fan_speed not in status
            other = self._make_device("23096725", 1)
            assert DeviceAttributes.follow_me not in other.process_message(
                self._response(body, message_type=5),
            )

    def test_bb_wired_follow_me_control_reply_does_not_replace_status(self) -> None:
        """Wait for a real status reply rather than treating the ACK as state."""
        device = self._make_device("23096633", 1)
        body = bytearray(75)
        body[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        body[10] = 0x40
        device.process_message(self._response(body))

        def confirm_send(
            _device: MideaDevice,
            _cmd: object,
            _query: bool = False,
            on_sent: Callable[[], None] | None = None,
        ) -> None:
            if on_sent is not None:
                on_sent()

        with (
            patch.object(
                MideaDevice,
                "build_send",
                autospec=True,
                side_effect=confirm_send,
            ),
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.follow_me, False)
            body[5:10] = bytes([0xC0, 0, 1, 0xC0, 0x02])
            body[10] = 0
            status = device.process_message(self._response(body, message_type=2))
            assert DeviceAttributes.follow_me not in status

            legacy = bytearray(MODEL_220F4047_C0_BODY)
            legacy[8] = 0
            status = device.process_message(self._response(legacy))
            assert DeviceAttributes.follow_me not in status
            assert device.attributes[DeviceAttributes.follow_me] is True
            assert not device.make_subprotocol_message_set().body[10] & 0x40

    def test_process_c1_frequency(self) -> None:
        """Test verified C1 model publishes compressor frequency."""
        device = self._make_device("22390001", 8)
        body = bytearray(15)
        body[0] = 0xC1
        body[3] = 0x41
        body[4] = 47
        body[5] = 49
        body[7] = 3
        body[8] = 229

        status = device.process_message(self._response(body))

        assert status[DeviceAttributes.compressor_frequency] == 47
        assert status[DeviceAttributes.target_compressor_frequency] == 49
        assert status[DeviceAttributes.compressor_current] == 3
        assert status[DeviceAttributes.compressor_voltage] == 229

    def test_bb_fresh_air_set_attribute(self) -> None:
        """Test BB model sends intake and exhaust single-control commands."""
        device = self._make_device("23096633", 1)
        with patch.object(device, "build_send") as build_send:
            device.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
            intake = build_send.call_args.args[0]
            assert isinstance(intake, SubProtocolFreshAirSet)
            assert intake.power is True
            assert intake.speed == 60
            assert intake.exhaust is False

            device.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
            exhaust = build_send.call_args.args[0]
            assert isinstance(exhaust, SubProtocolFreshAirSet)
            assert exhaust.power is True
            assert exhaust.speed == 80
            assert exhaust.exhaust is True

            device.set_attribute(DeviceAttributes.fresh_air_exhaust_power, False)
            exhaust_off = build_send.call_args.args[0]
            assert exhaust_off.power is False
            assert exhaust_off.exhaust is True

    def test_standard_bb_fresh_air_set_attribute(self) -> None:
        """Write the exact Lua's full BB mode and speed fields."""
        device = self._make_device("22396713", 1)
        with patch.object(device, "build_send") as build_send:
            device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
            enabled = build_send.call_args.args[0]
            assert isinstance(enabled, MessageSubProtocolSet)
            assert enabled._subprotocol_body[15:17] == bytes((1, 80))

            device.set_attribute(DeviceAttributes.fresh_air_power, False)
            disabled = build_send.call_args.args[0]
            assert disabled._subprotocol_body[15:17] == bytes((0, 1))

            device.set_attribute(DeviceAttributes.fresh_air_mode, "off")
            mode_off = build_send.call_args.args[0]
            assert mode_off._subprotocol_body[15:17] == bytes((0, 1))

            device.set_attribute(DeviceAttributes.fresh_air_fan_speed, 150)
            clamped = build_send.call_args.args[0]
            assert clamped._subprotocol_body[15:17] == bytes((1, 100))

            device.set_attribute(DeviceAttributes.fresh_air_fan_speed, 0)
            stopped = build_send.call_args.args[0]
            assert stopped._subprotocol_body[15:17] == bytes((0, 1))

        unknown = device.make_standard_bb_fresh_air_set(
            DeviceAttributes.fresh_air_mode,
            "unknown",
        )
        assert unknown._subprotocol_body[15:17] == bytes((0, 1))

    def test_standard_bb_fresh_air_requires_initial_status(self) -> None:
        """Reject unrelated full writes until fresh-air state is known."""
        device = self._make_device("22396713", 1)

        with pytest.raises(MideaLanError, match="Fresh-air state is unknown"):
            device.set_target_temperature(23, None)

    def test_standard_bb_fresh_air_pending_intent_is_preserved(self) -> None:
        """Keep a successful fresh-air intent in subsequent full writes."""
        device = self._make_device("22396713", 1)

        def confirm_send(
            _device: MideaDevice,
            _cmd: object,
            _query: bool = False,
            on_sent: Callable[[], None] | None = None,
        ) -> None:
            if on_sent is not None:
                on_sent()

        with patch.object(MideaDevice, "build_send", autospec=True) as base_send:
            base_send.side_effect = confirm_send
            device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
            device.set_target_temperature(23, None)

        follow_up = base_send.call_args.args[1]
        assert isinstance(follow_up, MessageSubProtocolSet)
        assert follow_up._subprotocol_body[15:17] == bytes((1, 80))

        stale = bytearray(30)
        stale[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
        stale[21:23] = bytes((0, 20))
        status = device.process_message(self._response(stale))
        assert DeviceAttributes.fresh_air_power not in status

        confirmed = bytearray(stale)
        confirmed[21:23] = bytes((1, 80))
        status = device.process_message(self._response(confirmed))
        assert status[DeviceAttributes.fresh_air_power] is True
        assert not device._bb_standard_fresh_air.entries

    def test_failed_standard_bb_fresh_air_write_is_not_pending(self) -> None:
        """Commit pending fresh-air intent only after the transport writes."""
        device = self._make_device("22396713", 1)

        with (
            patch.object(
                MideaDevice,
                "build_send",
                side_effect=MideaLanError("send failed"),
            ),
            pytest.raises(MideaLanError, match="send failed"),
        ):
            device.set_attribute(DeviceAttributes.fresh_air_power, True)

        assert not device._bb_standard_fresh_air.entries

    def test_confirmed_standard_bb_fresh_air_is_preserved(self) -> None:
        """Use confirmed state after pending intent expires or is absent."""
        device = self._make_device("22396713", 1)
        body = bytearray(30)
        body[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
        body[21:23] = bytes((1, 80))
        device.process_message(self._response(body))
        device._bb_standard_fresh_air.entries["fresh_air"] = ((False, 20), 0.0, 1)

        with patch.object(MideaDevice, "build_send") as base_send:
            device.set_target_temperature(23, None)

        message = base_send.call_args.args[0]
        assert isinstance(message, MessageSubProtocolSet)
        assert message._subprotocol_body[15:17] == bytes((1, 80))

    def test_standard_bb_fresh_air_forwards_send_callback(self) -> None:
        """Run a caller callback after recording the successful intent."""
        device = self._make_device("22396713", 1)
        message = device.make_standard_bb_fresh_air_set(
            DeviceAttributes.fresh_air_power,
            True,
        )
        callback = Mock()

        def confirm_send(
            _device: MideaDevice,
            _cmd: object,
            _query: bool = False,
            on_sent: Callable[[], None] | None = None,
        ) -> None:
            assert on_sent is not None
            on_sent()

        with patch.object(
            MideaDevice,
            "build_send",
            autospec=True,
            side_effect=confirm_send,
        ):
            device.build_send(message, on_sent=callback)

        callback.assert_called_once_with()

    def test_bb_fresh_air_exhaust_power_defaults_to_advertised_speed(self) -> None:
        """Test exhaust power-on uses a speed exposed by the preset list."""
        device = self._make_device("23096633", 1)

        with patch.object(device, "build_send") as build_send:
            device.set_attribute(DeviceAttributes.fresh_air_exhaust_power, True)

        message = build_send.call_args.args[0]
        assert isinstance(message, SubProtocolFreshAirSet)
        assert message.power is True
        assert message.speed == 80
        assert message.exhaust is True

    def test_bb_fresh_air_set_attribute_speed(self) -> None:
        """Test BB model sends intake and exhaust numeric speed commands."""
        device = self._make_device("23096633", 1)
        with patch.object(device, "build_send") as build_send:
            device.set_attribute(DeviceAttributes.fresh_air_fan_speed, 55)
            intake = build_send.call_args.args[0]
            assert isinstance(intake, SubProtocolFreshAirSet)
            assert intake.power is True
            assert intake.speed == 55
            assert intake.exhaust is False

            device.set_attribute(DeviceAttributes.fresh_air_exhaust_speed, 30)
            exhaust = build_send.call_args.args[0]
            assert isinstance(exhaust, SubProtocolFreshAirSet)
            assert exhaust.power is True
            assert exhaust.speed == 30
            assert exhaust.exhaust is True

            # Out-of-range values clamp to [0, 100]; 0 powers off and falls
            # back to the current speed. set_attribute does not itself
            # mutate _attributes, so the "current" exhaust speed used as a
            # fallback remains the model's advertised default.
            device.set_attribute(DeviceAttributes.fresh_air_exhaust_speed, 150)
            clamped = build_send.call_args.args[0]
            assert clamped.speed == 100

            device.set_attribute(DeviceAttributes.fresh_air_exhaust_speed, 0)
            zero_speed = build_send.call_args.args[0]
            assert zero_speed.power is False
            assert zero_speed.speed == 80

    def test_bb_fresh_air_unknown_mode_keeps_current_state(self) -> None:
        """An unknown preset leaves the existing intake state unchanged."""
        device = self._make_device("23096633", 1)

        message = device.make_subprotocol_fresh_air_set(
            DeviceAttributes.fresh_air_mode,
            "unknown",
        )

        assert message.power is False
        assert message.speed == 60

    def test_bb_fresh_air_unrelated_attribute_keeps_current_state(self) -> None:
        """An unrelated attribute falls through without changing intake state."""
        device = self._make_device("23096633", 1)

        message = device.make_subprotocol_fresh_air_set("unknown", True)

        assert message.power is False
        assert message.speed == 60

    @pytest.mark.parametrize(
        ("enabled", "trailer"),
        [(False, "e99a93"), (True, "e80c21")],
    )
    def test_bb_aux_heating_uses_vendor_single_control(
        self,
        enabled: bool,
        trailer: str,
    ) -> None:
        """Send the C0/02 PTC single-control frame without optimistic mutation."""
        device = self._make_device("23096633", 1)
        device._attributes[DeviceAttributes.aux_heating] = not enabled
        with patch.object(device, "build_send") as send:
            device.set_attribute(DeviceAttributes.aux_heating, enabled)

        send.assert_called_once()
        command = send.call_args.args[0]
        assert isinstance(command, SubProtocolAuxHeatingSet)
        expected = (
            "aa6800ffffc0000101000000000000000001c00254000001"
            + ("01" if enabled else "00")
            + "00" * 76
            + trailer
        )
        assert command.body == bytearray.fromhex(expected)
        assert device.attributes[DeviceAttributes.aux_heating] is (not enabled)

    @pytest.mark.parametrize("enabled", [False, True])
    def test_bb_aux_heating_pending_survives_stale_report_and_remerges(
        self,
        enabled: bool,
    ) -> None:
        """Keep PTC intent across stale replies, pre-built cmds, and expiry."""
        device = self._make_device("23096633", 1)
        device._writer = Mock()
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[7] = 0x80 if enabled else 0x40
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0) as clock,
        ):
            # Pre-built full-state command must pick up PTC intent added before send.
            prebuilt = device.make_subprotocol_message_set()
            assert prebuilt.body[7] == (0x80 if enabled else 0x40)

            device.set_attribute(DeviceAttributes.aux_heating, enabled)
            device.process_message(self._response(basic))
            device.build_send(prebuilt)
            sent_prebuilt = send.call_args.args[0]
            assert sent_prebuilt.body[7] == (0x40 if enabled else 0x80)
            assert sent_prebuilt.body[51] == 0x01
            assert sent_prebuilt.body[52] == 60
            # Caller's command object must remain unmutated for safe reuse.
            assert prebuilt.body[7] == (0x80 if enabled else 0x40)

            # A pre-built command sent after the grace period must drop expired PTC.
            expired = device.make_subprotocol_message_set()
            clock.return_value = 106.0
            device.build_send(expired)
            sent_expired = send.call_args.args[0]
            assert sent_expired.body[7] == (0x80 if enabled else 0x40)
            assert send.call_count == 3

        basic[7] = 0x40 if enabled else 0x80
        device.process_message(self._response(basic))
        assert device.attributes[DeviceAttributes.aux_heating] is enabled
        assert not device._bb_aux_heating_pending.entries

    def test_bb_aux_heat_mode_overrides_pending_and_survives_stale_report(self) -> None:
        """Explicit aux_heat_mode replaces PTC pending until confirmed or expired."""
        device = self._make_bb_legacy_device("23096633", 1)
        device._writer = Mock()
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[7] = 0x80
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0) as clock,
        ):
            device.set_attribute(DeviceAttributes.aux_heating, True)
            device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
            mode_cmd = send.call_args.args[0]
            assert isinstance(mode_cmd, MessageSubProtocolSet)
            assert mode_cmd.body[7] == 0x80
            assert mode_cmd.body[51] == 0x01
            assert mode_cmd.body[52] == 60

            # A delayed PTC-ON status reply must not undo the explicit off command.
            stale_on = bytearray(basic)
            stale_on[7] = 0x40
            device.process_message(self._response(stale_on))
            device.set_target_temperature(21.0, mode=None)
            assert send.call_args.args[0].body[7] == 0x80

            # Matching confirmation clears the pending override.
            device.process_message(self._response(basic))
            assert not device._bb_aux_heating_pending.entries

            device.set_attribute(DeviceAttributes.aux_heating, True)
            clock.return_value = 106.0
            device.process_message(self._response(basic))
            assert not device._bb_aux_heating_pending.entries

    @pytest.mark.parametrize(
        "action",
        [
            lambda d: d.set_target_temperature(21.5, mode=None),
            lambda d: d.set_attribute(DeviceAttributes.mode, 4),
            lambda d: d.set_attribute(DeviceAttributes.fan_speed, 80),
            lambda d: d.set_attribute(DeviceAttributes.eco_mode, True),
            lambda d: d.set_attribute(DeviceAttributes.boost_mode, True),
            lambda d: d.set_attribute(DeviceAttributes.sleep_mode, True),
            lambda d: d.set_attribute(DeviceAttributes.dry, True),
            lambda d: d.set_attribute(DeviceAttributes.aux_heat_mode, "off"),
        ],
    )
    def test_bb_fresh_air_survives_full_state_writes(
        self,
        action: Callable[[MideaACDevice], None],
    ) -> None:
        """Preserve intake/exhaust state across every 23096633 0x20 full write."""
        device = self._make_bb_legacy_device("23096633", 1)
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[6] = 0x01
        basic[7] = 0x80
        basic[51] = 0x41  # intake on + timer_effect bit 6 (must not be echoed)
        basic[52] = 60
        basic[53] = 100
        device.process_message(self._response(basic))

        with patch.object(device, "build_send") as send:
            action(device)

        send.assert_called_once()
        cmd = send.call_args.args[0]
        assert isinstance(cmd, MessageSubProtocolSet)
        assert cmd.body[1] == 98
        assert cmd.body[51] == 0x01
        assert cmd.body[52] == 60
        assert cmd.body[53] == 100
        assert cmd.body[87] == 0x40

    def test_bb_fresh_air_single_control_reuses_pending_speed(self) -> None:
        """Back-to-back queued speed/off/on commands keep the pending speed."""
        device = self._make_bb_legacy_device("23096633", 1)
        device._writer = Mock()
        loop = Mock()
        device._stream_loop = loop
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
            device.set_attribute(DeviceAttributes.fresh_air_power, False)
            device.set_attribute(DeviceAttributes.fresh_air_power, True)
            device.set_target_temperature(21.0, mode=None)
            queued = [call.args for call in loop.call_soon_threadsafe.call_args_list]
            send.assert_not_called()

            for callback, *args in queued:
                callback(*args)

            sent_cmds = [call.args[0] for call in send.call_args_list]
            assert (sent_cmds[0].power, sent_cmds[0].speed) == (True, 80)
            assert (sent_cmds[1].power, sent_cmds[1].speed) == (False, 80)
            assert (sent_cmds[2].power, sent_cmds[2].speed) == (True, 80)
            assert sent_cmds[3].body[51:53] == bytearray([0x01, 80])

        assert (
            device.make_subprotocol_fresh_air_set(
                DeviceAttributes.fresh_air_mode,
                "off",
            ).inherit_speed
            is True
        )
        assert (
            device.make_subprotocol_fresh_air_set(
                DeviceAttributes.fresh_air_fan_speed,
                0,
            ).inherit_speed
            is True
        )
        assert (
            device.make_subprotocol_fresh_air_set(
                DeviceAttributes.fresh_air_mode,
                "unknown",
            ).inherit_speed
            is True
        )

    def test_bb_aux_heat_mode_deferred_cache_sync(self) -> None:
        """Defer explicit aux_heat_mode cache sync until LAN write succeeds."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop = Mock()
        device._writer = writer
        device._stream_loop = loop
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[7] = 0x80
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_target_temperature(21.0, mode=None)
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            temp_cb, *temp_args = loop.call_soon_threadsafe.call_args_list[0].args
            mode_cb, *mode_args = loop.call_soon_threadsafe.call_args_list[1].args

            # Nothing is committed while commands sit in the executor queue.
            assert device.attributes[DeviceAttributes.aux_heating] is False
            assert not device._bb_aux_heating_pending.entries

            temp_cb(*temp_args)
            assert send.call_args.args[0].body[7] == 0x80

            mode_cb(*mode_args)
            assert send.call_args.args[0].body[7] == 0x40
            assert device.attributes[DeviceAttributes.aux_heating] is True
            assert device._bb_aux_heating_pending.entries["ptc"][:2] == (True, 105.0)

            # A failed queued off command must not mutate cache or pending.
            loop.call_soon_threadsafe.reset_mock()
            send.side_effect = ConnectionResetError
            device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
            fail_cb, *fail_args = loop.call_soon_threadsafe.call_args.args
            with patch.object(device, "close_socket") as close:
                fail_cb(*fail_args)
                close.assert_called_once()
            assert device.attributes[DeviceAttributes.aux_heating] is True
            assert device._bb_aux_heating_pending.entries["ptc"][:2] == (True, 105.0)

            # A dropped command on a stale writer must not mutate cache either.
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            send.side_effect = self._confirm_central_airflow_send
            device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
            stale_cb, *stale_args = loop.call_soon_threadsafe.call_args.args
            device._writer = Mock()
            stale_cb(*stale_args)
            send.assert_not_called()
            assert device.attributes[DeviceAttributes.aux_heating] is True
            assert device._bb_aux_heating_pending.entries["ptc"][:2] == (True, 105.0)

    def test_bb_aux_heat_mode_links_survive_queued_temp_and_overrides(self) -> None:
        """Keep forced power/mode/dry/fan_speed across queued follow-up writes."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop = Mock()
        device._writer = writer
        device._stream_loop = loop
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[6] = 0x10  # power off, dry on
        basic[7] = 0x80
        basic[11] = 0x01  # cool (mode=2)
        basic[13] = 60
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))
        device._attributes[DeviceAttributes.power] = False
        device._attributes[DeviceAttributes.mode] = 2
        device._attributes[DeviceAttributes.dry] = True
        device._attributes[DeviceAttributes.fan_speed] = 60

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0) as clock,
        ):
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            device.set_target_temperature(21.5, mode=None)
            queued = [call.args for call in loop.call_soon_threadsafe.call_args_list]
            for callback, *args in queued:
                callback(*args)

            mode_cmd, temp_cmd = (call.args[0] for call in send.call_args_list)
            assert (mode_cmd.power, mode_cmd.mode, mode_cmd.aux_heating) == (
                True,
                4,
                True,
            )
            assert (
                temp_cmd.power,
                temp_cmd.mode,
                temp_cmd.dry,
                temp_cmd.fan_speed,
                temp_cmd.aux_heating,
            ) == (True, 4, False, 60, True)

            # Non-BB frames leave pending mode/aux state intact.
            non_bb = bytearray(32)
            non_bb[0] = 0xC0
            non_bb[3] = 60
            device.process_message(self._response(non_bb))
            assert DeviceAttributes.mode in device._pending_mode_state

            # Explicit mode/fan_speed/power writes override pending fields.
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            device._attributes[DeviceAttributes.mode] = 3  # DRY
            device.set_attribute(DeviceAttributes.mode, 2)
            device.set_attribute(DeviceAttributes.fan_speed, 80)
            for callback, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                callback(*args)
            assert device._pending_mode_state[DeviceAttributes.mode][0] == 2
            assert device._pending_mode_state[DeviceAttributes.fan_speed][0] == 80

            # Explicit power=False clears pending mode; explicit off sets PTC off.
            loop.call_soon_threadsafe.reset_mock()
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            device.set_attribute(DeviceAttributes.power, False)
            for callback, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                callback(*args)
            assert DeviceAttributes.mode not in device._pending_mode_state
            assert device._pending_mode_state[DeviceAttributes.power][0] is False

            loop.call_soon_threadsafe.reset_mock()
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
            for callback, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                callback(*args)
            assert device._pending_mode_state[DeviceAttributes.aux_heating][0] is False

            # Matching BB status retires pending mode fields; expiry clears them.
            loop.call_soon_threadsafe.reset_mock()
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert DeviceAttributes.mode in device._pending_mode_state
            partial = bytearray(basic)
            partial[6] = 0x01
            partial[11] = 0x03  # heat (mode=4)
            partial[13] = 80
            device.process_message(self._response(partial))
            assert DeviceAttributes.mode not in device._pending_mode_state
            assert DeviceAttributes.power not in device._pending_mode_state
            assert DeviceAttributes.dry not in device._pending_mode_state
            # A follow-up BB status after confirmation is a no-op.
            device.process_message(self._response(partial))
            assert DeviceAttributes.mode not in device._pending_mode_state

            loop.call_soon_threadsafe.reset_mock()
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            # Keep pending dry when explicit mode write does not touch dry.
            assert DeviceAttributes.dry in device._pending_mode_state
            send.reset_mock()
            clock.return_value = 100.0
            device.set_target_temperature(22.0, mode=4)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert DeviceAttributes.dry in device._pending_mode_state
            clock.return_value = 106.0
            device.set_target_temperature(22.0, mode=None)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert DeviceAttributes.dry in device._pending_mode_state

            # Status report after deadline clears expired pending fields.
            loop.call_soon_threadsafe.reset_mock()
            clock.return_value = 200.0
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            clock.return_value = 206.0
            device.process_message(self._response(basic))
            assert not device._pending_mode_state

            # Mismatching status leaves pending fields intact.
            loop.call_soon_threadsafe.reset_mock()
            clock.return_value = 300.0
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            mismatch = bytearray(basic)
            mismatch[6] = 0x00
            mismatch[11] = 0x01
            mismatch[13] = 40
            device.process_message(self._response(mismatch))
            assert DeviceAttributes.mode in device._pending_mode_state

            # Offline status is ignored while writer-scoped tracker does not match.
            device._writer = None
            device.process_message(self._response(basic))
            assert DeviceAttributes.mode in device._pending_mode_state

    def test_bb_fresh_air_deferred_mode_commit_and_failure_safety(self) -> None:
        """Commit mode/power intent only after LAN send succeeds on 23096633."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer_a = Mock()
        loop = Mock()
        device._writer = writer_a
        device._stream_loop = loop
        device._attributes[DeviceAttributes.power] = False
        device._attributes[DeviceAttributes.mode] = 2

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch.object(device, "queue_refresh") as refresh,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0) as clock,
        ):
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_attribute(DeviceAttributes.power, False)
            device.set_target_temperature(21.5, mode=4)
            send.assert_not_called()
            assert refresh.call_count == 3
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2
            assert not device._pending_mode_state

            full = bytearray(75)
            full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            full[51] = 0x41
            full[52] = 60
            device.process_message(self._response(full))

            # Double queued mode=4, mode=3 then fresh-air invalidation keeps off/2.
            refresh.reset_mock()
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_attribute(DeviceAttributes.mode, 3)
            queued = [call.args for call in loop.call_soon_threadsafe.call_args_list]
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2
            device._bb_fresh_air_pending.state_known = False
            for cb, *args in queued:
                cb(*args)
            send.assert_not_called()
            assert refresh.call_count == 2
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2
            assert not device._pending_mode_state

            # Double queued mode=4, mode=3 then disconnect keeps off/2.
            loop.call_soon_threadsafe.reset_mock()
            device.process_message(self._response(full))
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_attribute(DeviceAttributes.mode, 3)
            queued = [call.args for call in loop.call_soon_threadsafe.call_args_list]
            device._writer = Mock()
            for cb, *args in queued:
                cb(*args)
            send.assert_not_called()
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2
            assert not device._pending_mode_state

            # Queued mode=4 failing with ConnectionResetError keeps off/2.
            loop.call_soon_threadsafe.reset_mock()
            device._writer = writer_a
            device.process_message(self._response(full))
            send.side_effect = ConnectionResetError
            device.set_attribute(DeviceAttributes.mode, 4)
            fail_cb, *fail_args = loop.call_soon_threadsafe.call_args.args
            with patch.object(device, "close_socket") as close:
                fail_cb(*fail_args)
                close.assert_called_once()
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2
            assert not device._pending_mode_state

            # First queued mode=4 succeeds, second mode=3 fails -> retains mode=4.
            loop.call_soon_threadsafe.reset_mock()
            send.side_effect = self._confirm_central_airflow_send
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_attribute(DeviceAttributes.mode, 3)
            cb1, *args1 = loop.call_soon_threadsafe.call_args_list[0].args
            cb2, *args2 = loop.call_soon_threadsafe.call_args_list[1].args
            cb1(*args1)
            assert device.attributes[DeviceAttributes.power] is True
            assert device.attributes[DeviceAttributes.mode] == 4
            send.side_effect = ConnectionResetError
            with patch.object(device, "close_socket") as close:
                cb2(*args2)
                close.assert_called_once()
            assert device.attributes[DeviceAttributes.power] is True
            assert device.attributes[DeviceAttributes.mode] == 4

            # Queued mode=4 followed by temp merges committed mode/power onto temp.
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            send.side_effect = self._confirm_central_airflow_send
            device._attributes[DeviceAttributes.power] = False
            device._attributes[DeviceAttributes.mode] = 2
            device._pending_mode_state.clear()
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_target_temperature(21.5, mode=None)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            temp_cmd = send.call_args.args[0]
            assert (temp_cmd.power, temp_cmd.mode) == (True, 4)

            # Expired pending mode is not merged on follow-up temp write.
            loop.call_soon_threadsafe.reset_mock()
            device._attributes[DeviceAttributes.power] = False
            device._attributes[DeviceAttributes.mode] = 2
            clock.return_value = 106.0
            device.set_target_temperature(21.0, mode=None)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            expired_cmd = send.call_args.args[0]
            assert (expired_cmd.power, expired_cmd.mode) == (False, 2)

            # Offline send with writer is None does not crash or touch pending.
            device._writer = None
            device._stream_loop = None
            device.process_message(self._response(full))
            with patch.object(MideaDevice, "build_send"):
                device.set_attribute(DeviceAttributes.mode, 4)
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2

    @pytest.mark.parametrize(
        ("aux_mode", "expected_mode"),
        [("aux_heat", 4), ("aux_only", 4), ("off", 2)],
    )
    def test_bb_aux_heat_mode_beats_pending_cool_mode(
        self,
        aux_mode: str,
        expected_mode: int,
    ) -> None:
        """Forced heat from aux_heat_mode overrides an earlier pending cool mode."""
        device = self._make_bb_legacy_device("23096633", 1)
        device._writer = Mock()
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[6] = 0x01
        basic[7] = 0x80
        basic[11] = 0x01  # cool (mode=2)
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.mode, 2)
            assert send.call_args.args[0].mode == 2
            device.set_attribute(DeviceAttributes.aux_heat_mode, aux_mode)
            assert send.call_args.args[0].mode == expected_mode
            device.set_target_temperature(21.5, mode=None)
            assert send.call_args.args[0].mode == expected_mode

    def test_bb_fresh_air_exhaust_on_retires_older_intake_pending(self) -> None:
        """Confirmed exhaust-on status clears older intake intent, not newer."""
        device = self._make_bb_legacy_device("23096633", 1)
        device._writer = Mock()
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[51] = 0x40
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
            device.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
            # Hardware clears intake bit when exhaust turns on via C0/02.
            exhaust_only = bytearray(basic)
            exhaust_only[51] = 0x42
            exhaust_only[52] = 60
            exhaust_only[53] = 80
            device.process_message(self._response(exhaust_only))
            device.set_target_temperature(21.0, mode=None)
            assert send.call_args.args[0].body[51] == 0x02

            # A newer intake-on command issued after exhaust-on stays pending.
            device.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
            device.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
            device.process_message(self._response(exhaust_only))
            device.set_target_temperature(21.0, mode=None)
            assert send.call_args.args[0].body[51] == 0x03

    def test_bb_fresh_air_pending_survives_stale_report_and_reconnect(self) -> None:
        """Preserve pending intake/exhaust state across stale replies and sockets."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer_a = Mock()
        writer_b = Mock()
        device._writer = writer_a
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[51] = 0x40
        basic[52] = 0
        basic[53] = 0
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0) as clock,
        ):
            device.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
            device.process_message(self._response(basic))
            device.set_target_temperature(21.0, mode=None)
            cmd = send.call_args.args[0]
            assert cmd.body[51] == 0x01
            assert cmd.body[52] == 60
            assert cmd.body[53] == 0

            # Switching to a new connection drops the previous writer's state.
            # One pending axis alone must not send stale state for the other.
            device._writer = writer_b
            assert device.make_subprotocol_message_set().bb_fresh_air_known is False
            device.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
            assert device._bb_fresh_air_pending.writer is writer_b
            assert False not in device._bb_fresh_air_pending.entries
            send.reset_mock()
            with patch.object(device, "queue_refresh") as refresh:
                device.set_target_temperature(21.0, mode=None)
                send.assert_not_called()
                refresh.assert_called_once()

            # Once both axes have active pending on the new writer, 90B is allowed.
            device.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
            device.set_target_temperature(21.0, mode=None)
            cmd = send.call_args.args[0]
            assert cmd.bb_fresh_air_known is True
            assert cmd.body[51:54] == bytearray([0x03, 60, 80])

            # Non-fresh-air frame leaves pending intact.
            short = bytearray(23)
            short[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            device.process_message(self._response(short))
            assert True in device._bb_fresh_air_pending.entries

            # Stale report on a new writer clears old pending without throwing.
            device._writer = writer_a
            device.process_message(self._response(basic))
            assert not device._bb_fresh_air_pending.entries

            # Stale report on active writer leaves pending intact; match clears it.
            device.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
            device.process_message(self._response(basic))
            assert True in device._bb_fresh_air_pending.entries
            exhaust_on = bytearray(basic)
            exhaust_on[51] = 0x42
            exhaust_on[53] = 80
            device.process_message(self._response(exhaust_on))
            assert True not in device._bb_fresh_air_pending.entries

            # An unconfirmed pending entry expires after the grace period.
            device.set_attribute(DeviceAttributes.fresh_air_power, False)
            clock.return_value = 106.0
            device.process_message(self._response(exhaust_on))
            assert not device._bb_fresh_air_pending.entries

    def test_bb_single_control_queue_failure_and_cloud_isolation(self) -> None:
        """Commit BB single-control pending only after an active LAN write."""
        device = self._make_device("23096633", 1)
        old_writer = Mock()
        loop = Mock()
        device._writer = old_writer
        device._stream_loop = loop
        callback = Mock()

        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.set_attribute(DeviceAttributes.aux_heating, True)
            ptc_cb, *ptc_args = loop.call_soon_threadsafe.call_args.args
            device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
            fa_cb, *fa_args = loop.call_soon_threadsafe.call_args.args
            # Merely queuing commands must not commit pending intent.
            assert not device._bb_aux_heating_pending.entries
            assert not device._bb_fresh_air_pending.entries
            send.assert_not_called()

            # A queued write dropped after reconnect must not commit pending.
            device._writer = Mock()
            ptc_cb(*ptc_args)
            fa_cb(*fa_args)
            send.assert_not_called()
            assert not device._bb_aux_heating_pending.entries
            assert not device._bb_fresh_air_pending.entries

            # Failing scheduled write closes socket without committing pending.
            active_writer = Mock()
            device._writer = active_writer
            send.side_effect = ConnectionResetError
            device.set_attribute(DeviceAttributes.aux_heating, True)
            fail_cb, *fail_args = loop.call_soon_threadsafe.call_args.args
            with patch.object(device, "close_socket") as close:
                fail_cb(*fail_args)
                close.assert_called_once()
            assert not device._bb_aux_heating_pending.entries

            # Successful send publishes pending and invokes on_sent.
            send.side_effect = self._confirm_central_airflow_send
            device._stream_loop = None
            device.build_send(
                SubProtocolFreshAirSet(ProtocolVersion.V1, True, 80),
                on_sent=callback,
            )
            callback.assert_called_once()
            assert device._bb_fresh_air_pending.entries[False][0] == (True, 80)

        # Offline/cloud path (writer is None) neither commits nor reuses pending.
        device._writer = None
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[51] = 0x41
        full[52] = 60
        device.process_message(self._response(full))
        device._bb_aux_heating_pending.record(
            active_writer,
            "ptc",
            True,
            100.0,
            100.0,
        )
        with (
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
            patch.object(MideaDevice, "build_send") as super_send,
        ):
            device.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
            offline_cmd = device.make_subprotocol_message_set()
            assert offline_cmd.aux_heating is False
            device.build_send(offline_cmd)
        assert super_send.call_count == 2
        assert device._bb_fresh_air_pending.writer is None

    def test_bb_fresh_air_build_send_merges_pending_on_send(self) -> None:
        """Refresh fresh-air fields right before LAN send and handle offline path."""
        device = self._make_device("23096633", 1)
        writer = Mock()
        device._writer = writer
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[51] = 0x40
        device.process_message(self._response(basic))

        device._bb_fresh_air_pending.record(writer, False, (True, 40), 100.0, 100.0)
        live_cmd = device.make_subprotocol_message_set()
        live_cmd.bb_fresh_air_power = False
        live_cmd.bb_fresh_air_fan_speed = 0
        callback = Mock()

        def invoke_on_sent(
            _cmd: MessageSubProtocolSet,
            _query: bool,
            on_sent: Callable[[], None],
            *,
            lan_only: bool,
        ) -> None:
            assert lan_only is True
            on_sent()

        with (
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=invoke_on_sent,
            ) as send_live,
        ):
            device.build_send(live_cmd, on_sent=callback)
        send_live.assert_called_once()
        sent_live = send_live.call_args.args[0]
        assert sent_live.bb_fresh_air_power is True
        assert sent_live.bb_fresh_air_fan_speed == 40
        assert live_cmd.bb_fresh_air_power is False
        callback.assert_called_once()

    def test_bb_fresh_air_unknown_state_and_non_target_models(self) -> None:
        """Skip unconfirmed 90B fresh-air encoding and leave others intact."""
        device = self._make_device("23096633", 1)
        writer = Mock()
        device._writer = writer
        assert device.attributes[DeviceAttributes.fresh_air_exhaust_power] is None
        assert device.attributes[DeviceAttributes.fresh_air_exhaust_speed] is None

        # Before any complete BB fresh-air status, do not fabricate 00 00 00.
        cmd = device.make_subprotocol_message_set()
        assert cmd.bb_fresh_air is True
        assert cmd.bb_fresh_air_known is False
        assert cmd.body[1] == 45

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch.object(device, "queue_refresh") as refresh,
        ):
            device.build_send(cmd)
            send.assert_not_called()
            refresh.assert_called_once()
        assert cmd.bb_fresh_air_known is False

        # Short status frames do not mark fresh-air state as confirmed.
        short = bytearray(6 + 49)
        short[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        device.process_message(self._response(short))
        assert device._bb_fresh_air_pending.state_known is False

        # A pre-built command upgrades to 90B once complete status arrives.
        prebuilt = device.make_subprotocol_message_set()
        assert prebuilt.body[1] == 45
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[51] = 0x41
        full[52] = 60
        full[53] = 100
        device.process_message(self._response(full))
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.build_send(prebuilt)
        sent_prebuilt = send.call_args.args[0]
        assert sent_prebuilt.bb_fresh_air_known is True
        assert sent_prebuilt.body[1] == 98
        assert sent_prebuilt.body[51:54] == bytearray([0x01, 60, 100])
        assert prebuilt.bb_fresh_air_known is False

        # Reconnect reset clears confirmed fresh-air and pending state.
        device.reset_init_query()
        assert device._bb_fresh_air_pending.state_known is False
        assert device._bb_fresh_air_pending.state_writer is None
        assert not device._bb_fresh_air_pending.entries

        for model, subtype in (("23096633", 8), ("23096725", 1), ("22396569", 1)):
            other = self._make_device(model, subtype)
            other._used_subprotocol = True
            other_cmd = other.make_subprotocol_message_set()
            assert other_cmd.bb_fresh_air is False
            assert other_cmd.body[1] == 45
            with patch.object(other, "build_send") as send:
                other.set_attribute(DeviceAttributes.aux_heating, False)
            sent = send.call_args.args[0]
            assert isinstance(sent, MessageSubProtocolSet)
            assert sent.body[1] == 45

        # Independent capability flags stay isolated on full-state writes.
        fresh_only = self._make_device("23096633", 1)
        fresh_only._writer = writer
        fresh_only._model_capabilities = ACModelCapabilities(
            uses_bb_protocol=True,
            bb_control_layout=BBControlLayout.AC_23096633_V1,
            has_bb_fresh_air=True,
        )
        fresh_only._bb_aux_heating_pending.record(writer, "ptc", True, 100.0, 100.0)
        with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
            fresh_cmd = fresh_only.make_subprotocol_message_set()
        assert fresh_cmd.bb_fresh_air is True
        assert fresh_cmd.aux_heating is False

        ptc_only = self._make_device("23096633", 1)
        ptc_only._writer = writer
        ptc_only._model_capabilities = ACModelCapabilities(
            uses_bb_protocol=True,
            has_bb_ptc_single_control=True,
        )
        ptc_only._bb_aux_heating_pending.record(writer, "ptc", True, 100.0, 100.0)
        with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
            ptc_cmd = ptc_only.make_subprotocol_message_set()
        assert ptc_cmd.bb_fresh_air is False
        assert ptc_cmd.aux_heating is True

    def test_bb_confirmed_mode_survives_intervening_queued_temp(self) -> None:
        """A confirmed mode status must not let a queued temp revert off/cool."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop = Mock()
        device._writer = writer
        device._stream_loop = loop
        off_cool = bytearray(75)
        off_cool[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        off_cool[6] = 0x00
        off_cool[7] = 0x80
        off_cool[11] = 0x00  # cool (mode=2)
        off_cool[51] = 0x41
        off_cool[52] = 60
        device.process_message(self._response(off_cool))

        on_heat = bytearray(off_cool)
        on_heat[6] = 0x01
        on_heat[11] = 0x03  # heat (mode=4)

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_target_temperature(23.0, mode=None)
            mode_cb, *mode_args = loop.call_soon_threadsafe.call_args_list[0].args
            temp_cb, *temp_args = loop.call_soon_threadsafe.call_args_list[1].args
            mode_cb(*mode_args)
            device.process_message(self._response(on_heat))
            assert not device._pending_mode_state
            temp_cb(*temp_args)
            mode_cmd, temp_cmd = (call.args[0] for call in send.call_args_list)
            assert (mode_cmd.power, mode_cmd.mode) == (True, 4)
            assert (temp_cmd.power, temp_cmd.mode) == (True, 4)

            # Same check for aux_heat_mode="aux_heat" confirmed before temp runs.
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            device.process_message(self._response(off_cool))
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            device.set_target_temperature(23.0, mode=None)
            aux_cb, *aux_args = loop.call_soon_threadsafe.call_args_list[0].args
            temp_cb, *temp_args = loop.call_soon_threadsafe.call_args_list[1].args
            aux_cb(*aux_args)
            on_heat_ptc = bytearray(on_heat)
            on_heat_ptc[7] = 0x40
            device.process_message(self._response(on_heat_ptc))
            temp_cb(*temp_args)
            temp_cmd = send.call_args_list[1].args[0]
            assert (temp_cmd.power, temp_cmd.mode, temp_cmd.aux_heating) == (
                True,
                4,
                True,
            )

    def test_bb_reconnect_clears_pending_mode_state(self) -> None:
        """Reconnect clears pending mode so writer B status is never masked."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer_a = Mock()
        writer_b = Mock()
        device._writer = writer_a
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[6] = 0x00
        basic[7] = 0x80
        basic[11] = 0x00  # cool (mode=2)
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            assert device._pending_mode_state
            device.close_socket()
            assert not device._pending_mode_state
            device._writer = writer_b
            device.process_message(self._response(basic))
            device.set_target_temperature(23.0, mode=None)
            temp_cmd = send.call_args.args[0]
            assert (temp_cmd.power, temp_cmd.mode, temp_cmd.aux_heating) == (
                False,
                2,
                False,
            )

    def test_bb_aux_heat_mode_off_inherits_dry_cleanup_links(self) -> None:
        """Queued aux_heat_mode=off after aux_heat from DRY clears dry and fan."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop = Mock()
        device._writer = writer
        device._stream_loop = loop
        dry = bytearray(75)
        dry[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        dry[6] = 0x11  # power on, dry on
        dry[7] = 0x80
        dry[11] = 0x01  # dry (mode=3)
        dry[13] = 40
        dry[51] = 0x41
        dry[52] = 60
        device.process_message(self._response(dry))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)

        first, second = (call.args[0] for call in send.call_args_list)
        assert (first.power, first.mode, first.dry, first.fan_speed) == (
            True,
            4,
            False,
            102,
        )
        assert (
            second.power,
            second.mode,
            second.dry,
            second.fan_speed,
            second.aux_heating,
        ) == (True, 4, False, 102, False)
        assert second.body[6] == 0x03

    def test_bb_cloud_only_preserves_state_without_on_sent(self) -> None:
        """Real cloud-only coroutine sends preserve BB intent before readback."""
        device = self._make_bb_legacy_device("23096633", 1)
        device.set_cloud_only(True)
        device._is_run = True
        sent_frames: list[bytes] = []
        done = threading.Event()
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)
        device._loop = loop

        async def fake_cloud_send(data: bytes) -> bytes | None:
            sent_frames.append(data)
            if len(sent_frames) >= 6:
                done.set()
            return None

        device.set_cloud_send_factory(fake_cloud_send)
        try:
            full = bytearray(75)
            full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            full[6] = 0x00
            full[7] = 0x80
            full[11] = 0x00  # cool (mode=2)
            full[51] = 0x41
            full[52] = 60
            device.process_message(self._response(full))
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                device.set_attribute(DeviceAttributes.follow_me, True)
                device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
                device.set_attribute(DeviceAttributes.fresh_air_power, False)
                device.set_attribute(DeviceAttributes.fresh_air_power, True)
                device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                device.set_target_temperature(23.0, mode=None)
            assert done.wait(timeout=2)
            # Last frame is the 0x20 full-state temperature write (body starts at 10).
            temp_frame = sent_frames[-1]
            temp_body = temp_frame[10:-1]
            assert temp_body[6] & 0x01  # power on
            assert temp_body[7] == 0x40  # PTC on
            assert temp_body[10] & 0x40  # wired Follow Me on
            assert temp_body[11] == 0x03  # heat mode
            assert temp_body[51:53] == b"\x01\x50"  # intake on, speed 80

            # Closing cloud-only loop rejects sends without committing pending.
            device._bb_aux_heating_pending.pop("ptc")
            device._loop = None
            with pytest.raises(SocketException):
                device.set_attribute(DeviceAttributes.aux_heating, True)
            assert not device._bb_aux_heating_pending.entries
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_explicit_power_and_factory_edits_survive_queued_writes(self) -> None:
        """Preserve explicit power toggles and direct factory edits on 23096633."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop = Mock()
        device._writer = writer
        device._stream_loop = loop
        basic = bytearray(75)
        basic[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        basic[6] = 0x00  # power off
        basic[7] = 0x80
        basic[11] = 0x00  # cool (mode=2)
        basic[51] = 0x41
        basic[52] = 60
        device.process_message(self._response(basic))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            # mode=4 -> power=False -> temp must stay power=False.
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_attribute(DeviceAttributes.power, False)
            device.set_target_temperature(23.0, mode=None)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            states = [(c.args[0].power, c.args[0].mode) for c in send.call_args_list]
            assert states == [(True, 4), (False, 4), (False, 4)]

            # power=True -> temp from off must stay power=True.
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            device.process_message(self._response(basic))
            device.set_attribute(DeviceAttributes.power, True)
            device.set_target_temperature(23.0, mode=None)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            states = [(c.args[0].power, c.args[0].mode) for c in send.call_args_list]
            assert states == [(True, 2), (True, 2)]

            # Direct factory edits are honored without explicit_fields.
            send.reset_mock()
            device._stream_loop = None
            device.process_message(self._response(basic))
            edited = device.make_subprotocol_message_set()
            edited.power = True
            edited.mode = 4
            edited.aux_heating = True
            device.build_send(edited)
            assert (edited.power, edited.mode, edited.aux_heating) == (True, 4, True)

            # Confirmed power=True/cool still honors direct edit to False/heat.
            on_cool = bytearray(basic)
            on_cool[6] = 0x01
            device.process_message(self._response(on_cool))
            edited_off = device.make_subprotocol_message_set()
            edited_off.power = False
            edited_off.mode = 4
            device.build_send(edited_off)
            assert (edited_off.power, edited_off.mode) == (False, 4)

    def test_bb_dry_cleanup_survives_confirmation_and_mode_change(self) -> None:
        """Keep dry=False/fan=102 across X11 confirms, off, and plain mode=4."""
        device = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop = Mock()
        device._writer = writer
        device._stream_loop = loop
        dry = bytearray(75)
        dry[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        dry[6] = 0x11  # power on, dry on
        dry[7] = 0x80
        dry[11] = 0x01  # dry (mode=3)
        dry[13] = 40
        dry[51] = 0x41
        dry[52] = 60
        heat_clean = bytearray(dry)
        heat_clean[6] = 0x01
        heat_clean[7] = 0x40
        heat_clean[11] = 0x03  # heat (mode=4)
        heat_clean[13] = 102

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            # aux_heat -> X11 confirms -> queued off & temp keep dry=False, fan=102.
            device.process_message(self._response(dry))
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
            device.set_target_temperature(23.0, mode=None)
            cbs = [call.args for call in loop.call_soon_threadsafe.call_args_list]
            cbs[0][0](*cbs[0][1:])
            device.process_message(self._response(heat_clean))
            cbs[1][0](*cbs[1][1:])
            cbs[2][0](*cbs[2][1:])
            off_cmd, temp_cmd = (c.args[0] for c in send.call_args_list[1:])
            assert (off_cmd.mode, off_cmd.dry, off_cmd.fan_speed) == (4, False, 102)
            assert (temp_cmd.mode, temp_cmd.dry, temp_cmd.fan_speed) == (4, False, 102)

            # Plain mode=4 -> queued temp without intervening X11 keeps cleanup.
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            device.process_message(self._response(dry))
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_target_temperature(23.0, mode=None)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            mode_cmd, temp_cmd = (c.args[0] for c in send.call_args_list)
            assert (mode_cmd.mode, mode_cmd.dry, mode_cmd.fan_speed) == (4, False, 102)
            assert (temp_cmd.mode, temp_cmd.dry, temp_cmd.fan_speed) == (4, False, 102)

    def test_bb_cloud_failure_rollback_and_offline_connect_race(self) -> None:
        """Roll back failed cloud coroutines and block offline-to-LAN races."""
        device = self._make_device("23096633", 1)
        device.set_cloud_only(True)
        device._is_run = True
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[6] = 0x00
        full[7] = 0x80
        full[11] = 0x00  # cool
        full[51] = 0x41
        full[52] = 60
        device.process_message(self._response(full))

        loop = asyncio.new_event_loop()
        ready = threading.Event()
        failed_all = threading.Event()
        fail_next = True

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)
        device._loop = loop

        async def flaky_cloud_send(_data: bytes) -> bytes | None:
            if fail_next:
                raise SocketException("cloud failed")
            failed_all.set()
            return None

        def drain_loop() -> None:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)

        device.set_cloud_send_factory(flaky_cloud_send)
        try:
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                for attr, val in (
                    (DeviceAttributes.follow_me, True),
                    (DeviceAttributes.aux_heating, True),
                    (DeviceAttributes.fresh_air_mode, "high"),
                    (DeviceAttributes.aux_heat_mode, "aux_heat"),
                ):
                    device.set_attribute(attr, val)
                    drain_loop()
            assert not device._bb_wired_follow_me.entries
            assert not device._bb_aux_heating_pending.entries
            assert not device._bb_fresh_air_pending.entries
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2
            assert device.attributes[DeviceAttributes.aux_heating] is False
            assert device.attributes[DeviceAttributes.aux_heat_mode] == "off"

            # Late failure of an earlier command must not undo a newer command.
            failed_all.clear()
            fail_next = False
            gate = asyncio.Event()
            first_started = threading.Event()
            call_no = 0

            async def racing_cloud_send(_data: bytes) -> bytes | None:
                nonlocal call_no
                call_no += 1
                if call_no == 1:
                    first_started.set()
                    await gate.wait()
                    raise SocketException("late fail")
                failed_all.set()
                return None

            device.set_cloud_send_factory(racing_cloud_send)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                device.set_attribute(DeviceAttributes.fresh_air_mode, "low")
                assert first_started.wait(timeout=2)
                device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
                assert failed_all.wait(timeout=2)
                loop.call_soon_threadsafe(gate.set)
                drain_loop()
            assert device._bb_fresh_air_pending.entries[False][0] == (True, 80)

            # Failing fresh-air update restores previous pending value, and
            # failing aux_heat_mode after a newer mode leaves newer mode intact.
            fail_next = True
            device.set_cloud_send_factory(flaky_cloud_send)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                device.set_attribute(DeviceAttributes.fresh_air_mode, "low")
                drain_loop()
                assert device._bb_fresh_air_pending.entries[False][0] == (True, 80)
            gate2 = asyncio.Event()
            aux_started = threading.Event()
            aux_call = 0

            async def racing_aux_cloud(_data: bytes) -> bytes | None:
                nonlocal aux_call
                aux_call += 1
                if aux_call == 1:
                    aux_started.set()
                    await gate2.wait()
                    raise SocketException("late aux fail")
                return None

            device.set_cloud_send_factory(racing_aux_cloud)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                assert aux_started.wait(timeout=2)
                device.set_attribute(DeviceAttributes.mode, 2)
                loop.call_soon_threadsafe(gate2.set)
                drain_loop()
                assert device.attributes[DeviceAttributes.mode] == 2
                # Also exercise PTC rollback when prev entry is restored.
                device._bb_aux_heating_pending.record(None, "ptc", True, 5.0, 100.0)
                device.set_cloud_send_factory(flaky_cloud_send)
                device.set_attribute(DeviceAttributes.aux_heating, False)
                drain_loop()
                assert device._bb_aux_heating_pending.entries["ptc"][0] is True

            # Writerless non-cloud send invokes callback unlocked and rejects
            # if connect() lands mid-serialize().
            offline = self._make_device("23096633", 1)
            offline_cb = Mock()

            def check_unlocked_and_send(
                _dev: MideaDevice,
                _cmd: object,
                _query: bool = False,
                on_sent: Callable[[], None] | None = None,
            ) -> None:
                assert on_sent is not None
                on_sent()

            with patch.object(
                MideaDevice,
                "build_send",
                autospec=True,
                side_effect=check_unlocked_and_send,
            ):
                offline.build_send(
                    SubProtocolAuxHeatingSet(ProtocolVersion.V1, True),
                    on_sent=offline_cb,
                )
            offline_cb.assert_called_once_with()

            cmd = SubProtocolAuxHeatingSet(ProtocolVersion.V1, True)
            orig_serialize = cmd.serialize

            def connect_mid_serialize() -> bytearray:
                offline._reader = Mock()
                offline._writer = Mock()
                return orig_serialize()

            cmd.serialize = connect_mid_serialize  # type: ignore[method-assign]
            with pytest.raises(SocketException, match="Connection changed"):
                offline.build_send(cmd)
            assert not offline._bb_aux_heating_pending.entries

            # Same unlocked offline callback path for MessageSubProtocolSet.
            offline2 = self._make_device("23096633", 1)
            offline2.process_message(self._response(full))
            offline2_cb = Mock()
            with patch.object(
                MideaDevice,
                "build_send",
                autospec=True,
                side_effect=check_unlocked_and_send,
            ):
                offline2.build_send(
                    offline2.make_subprotocol_message_set(),
                    on_sent=offline2_cb,
                )
            offline2_cb.assert_called_once_with()

            # Late failure on single-control PTC / aux_heat_mode leaves newer seq.
            gate3 = asyncio.Event()
            ptc_started = threading.Event()
            ptc_call = 0

            async def racing_ptc_cloud(_data: bytes) -> bytes | None:
                nonlocal ptc_call
                ptc_call += 1
                if ptc_call == 1:
                    ptc_started.set()
                    await gate3.wait()
                    raise SocketException("late ptc fail")
                return None

            device.set_cloud_send_factory(racing_ptc_cloud)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                device.set_attribute(DeviceAttributes.aux_heating, False)
                assert ptc_started.wait(timeout=2)
                device.set_attribute(DeviceAttributes.aux_heating, True)
                loop.call_soon_threadsafe(gate3.set)
                drain_loop()
                assert device._bb_aux_heating_pending.entries["ptc"][0] is True
                gate4 = asyncio.Event()
                ptc_started.clear()
                ptc_call = 0

                async def racing_aux_state_cloud(_data: bytes) -> bytes | None:
                    nonlocal ptc_call
                    ptc_call += 1
                    if ptc_call == 1:
                        ptc_started.set()
                        await gate4.wait()
                        raise SocketException("late aux state fail")
                    return None

                device.set_cloud_send_factory(racing_aux_state_cloud)
                device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                assert ptc_started.wait(timeout=2)
                device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
                loop.call_soon_threadsafe(gate4.set)
                drain_loop()
                assert device._bb_aux_heating_pending.entries["ptc"][0] is False
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_cloud_failure_rollback_airflow_standard_and_fan_gen(self) -> None:
        """Roll back airflow/standard fresh air and guard explicit fan speed."""
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)

        def drain_loop() -> None:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)

        async def fail_cloud_send(_data: bytes) -> bytes | None:
            raise SocketException("cloud failed")

        try:
            # Explicit fan_speed update bumps generation so a late cloud
            # failure of an earlier aux_heat_mode cannot clobber fan_speed.
            device = self._make_device("23096633", 1)
            device.set_cloud_only(True)
            device._is_run = True
            device._loop = loop
            full = bytearray(75)
            full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            full[6] = 0x00
            full[7] = 0x80
            full[11] = 0x00  # cool
            full[51] = 0x41
            full[52] = 60
            device.process_message(self._response(full))
            gate = asyncio.Event()
            started = threading.Event()
            calls = 0

            async def racing_aux_fan_cloud(_data: bytes) -> bytes | None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    started.set()
                    await gate.wait()
                    raise SocketException("late aux fail before fan")
                return None

            device.set_cloud_send_factory(racing_aux_fan_cloud)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                assert started.wait(timeout=2)
                device.set_attribute(DeviceAttributes.fan_speed, 80)
                loop.call_soon_threadsafe(gate.set)
                drain_loop()
                assert device.attributes[DeviceAttributes.fan_speed] == 80

            # Cloud failure on bb_airflow (22396559) rolls back pending axis.
            airflow_dev = self._make_device("22396559", 1)
            airflow_dev.set_cloud_only(True)
            airflow_dev._is_run = True
            airflow_dev._loop = loop
            airflow_dev.set_cloud_send_factory(fail_cloud_send)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                airflow_dev.set_attribute(DeviceAttributes.swing_vertical, True)
                drain_loop()
            assert not airflow_dev._bb_airflow_pending.entries

            # Cloud failure on standard fresh air (22396713) rolls back pending.
            std_dev = self._make_device("22396713", 1)
            std_dev.set_cloud_only(True)
            std_dev._is_run = True
            std_dev._loop = loop
            std_dev.set_cloud_send_factory(fail_cloud_send)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                std_dev.set_attribute(DeviceAttributes.fresh_air_mode, "high")
                drain_loop()
            assert not std_dev._bb_standard_fresh_air.entries

            # Synchronous cloud error callback suppresses post-lock on_sent().
            sync_cb = Mock()

            def sync_fail_build_send(
                _dev: MideaDevice,
                _cmd: object,
                _query: bool,
                _on_sent: Callable[[], None] | None,
                *,
                lan_only: bool = False,
                reject_lan: bool = False,
                on_cloud_error: Callable[[], None] | None = None,
            ) -> None:
                del lan_only, reject_lan
                assert on_cloud_error is not None
                on_cloud_error()

            aux_cmd = device._make_aux_heat_mode_set("aux_heat")
            assert aux_cmd is not None
            with patch.object(
                MideaDevice,
                "_build_send",
                autospec=True,
                side_effect=sync_fail_build_send,
            ):
                device.build_send(aux_cmd, on_sent=sync_cb)
            sync_cb.assert_not_called()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_r3_mode_dry_factory_reconnect_and_limits(self) -> None:
        """Cover R3 mode, DRY cleanup, factory reuse, reconnect, and limits."""
        # Standard 22396713: skipped aux_heat_mode leaves cache clean, and
        # queued aux_heat_mode -> temp carries aux_heating into the temp frame.
        std = self._make_device("22396713", 1)
        writer = Mock()
        loop = Mock()
        std._writer = writer
        std._stream_loop = loop
        std._attributes[DeviceAttributes.power] = False
        std._attributes[DeviceAttributes.mode] = 2
        std._attributes[DeviceAttributes.aux_heating] = False
        with (
            patch.object(std, "close_socket") as close,
            patch.object(std, "queue_refresh") as refresh,
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0) as clock,
        ):
            std._bb_standard_fresh_air.record(
                writer,
                "fresh_air",
                (True, 80),
                5.0,
                100.0,
            )
            std.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            cb, *args = loop.call_soon_threadsafe.call_args.args
            clock.return_value = 106.0
            cb(*args)
            close.assert_not_called()
            refresh.assert_called_once()
            assert std.attributes[DeviceAttributes.power] is False
            assert std.attributes[DeviceAttributes.mode] == 2
            assert std.attributes[DeviceAttributes.aux_heating] is False
            assert std.attributes[DeviceAttributes.aux_heat_mode] == "off"
            std.set_attribute(DeviceAttributes.fresh_air_power, False)
            cb2, *args2 = loop.call_soon_threadsafe.call_args.args
            cb2(*args2)
            assert (
                send.call_args.args[0].power,
                send.call_args.args[0].mode,
                send.call_args.args[0].aux_heating,
            ) == (False, 2, False)

            initial = bytearray(30)
            initial[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
            initial[21:23] = bytes((1, 20))
            std.process_message(self._response(initial))
            loop.call_soon_threadsafe.reset_mock()
            std.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            std.set_target_temperature(23.0, mode=None)
            for queued_cb, *queued_args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                queued_cb(*queued_args)
            assert send.call_args.args[0].aux_heating is True

            # Reconnect reverts unconfirmed optimistic heating on 22396713.
            std.process_message(self._response(initial))
            loop.call_soon_threadsafe.reset_mock()
            std.set_attribute(DeviceAttributes.mode, 4)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert std.attributes[DeviceAttributes.power] is True
        std.close_socket()
        writer_b = Mock()
        std._writer = writer_b
        std._stream_loop = loop
        std.process_message(self._response(initial))
        loop.call_soon_threadsafe.reset_mock()
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            std.set_attribute(DeviceAttributes.fresh_air_power, False)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert (send.call_args.args[0].power, send.call_args.args[0].mode) == (
                False,
                2,
            )

        # 23096633: mode commit keeps pending dry/fan, DRY cleanup resolves at
        # dispatch, non-explicit fan_speed isn't reverted, factory edits/reuse
        # don't fabricate power=True, reconnect reverts unconfirmed heating, and
        # off-loop mode change refreshes temperature limits.
        dev = self._make_bb_legacy_device("23096633", 1)
        dev._writer = writer
        dev._stream_loop = loop
        loop.call_soon_threadsafe.reset_mock()
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[6] = 0x11  # power on, dry on
        full[7] = 0x80
        full[11] = 0x01  # dry (mode=3)
        full[13] = 40
        full[51] = 0x41
        full[52] = 60
        dev.process_message(self._response(full))
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            # Astra #5 / Neon #2.1: mode=4 -> temp(23, 4) -> stale DRY -> temp(22).
            dev.set_attribute(DeviceAttributes.mode, 4)
            dev.set_target_temperature(23.0, mode=4)
            for queued_cb, *queued_args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                queued_cb(*queued_args)
            dev.process_message(self._response(full))
            loop.call_soon_threadsafe.reset_mock()
            dev.set_target_temperature(22.0, mode=None)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            last = send.call_args.args[0]
            assert (last.mode, last.dry, last.fan_speed) == (4, False, 102)

            # Astra #6: DRY -> heat -> fan 80 -> aux_heat sends 102, 80, 80.
            dev.process_message(self._response(full))
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            dev.set_attribute(DeviceAttributes.mode, 4)
            dev.set_attribute(DeviceAttributes.fan_speed, 80)
            dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            for queued_cb, *queued_args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                queued_cb(*queued_args)
            speeds = [call.args[0].fan_speed for call in send.call_args_list]
            assert speeds == [102, 80, 80]

            # Neon #3.1: COOL -> aux_heat does not pin fan_speed=40.
            dev.reset_init_query()
            cool = bytearray(full)
            cool[6] = 0x01
            cool[11] = 0x00
            cool[13] = 40
            dev.process_message(self._response(cool))
            loop.call_soon_threadsafe.reset_mock()
            dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            panel = bytearray(cool)
            panel[7] = 0x40
            panel[11] = 0x03
            panel[13] = 102
            dev.process_message(self._response(panel))
            loop.call_soon_threadsafe.reset_mock()
            dev.set_target_temperature(26.0, mode=None)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert send.call_args.args[0].fan_speed == 102

            # Astra #8 / Neon #2.2: factory edit mode=4 stays off, power=False+mode=4
            # preserves mode=4, and reusing factory_cmd does not pollute intent.
            off_cool = bytearray(cool)
            off_cool[6] = 0x00
            dev.process_message(self._response(off_cool))
            factory = dev.make_subprotocol_message_set()
            factory.mode = 4
            loop.call_soon_threadsafe.reset_mock()
            dev.build_send(factory)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert (send.call_args.args[0].power, send.call_args.args[0].mode) == (
                False,
                4,
            )
            assert factory.power is False
            dev.process_message(self._response(off_cool))
            loop.call_soon_threadsafe.reset_mock()
            dev.set_target_temperature(24.0, mode=None)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert (send.call_args.args[0].power, send.call_args.args[0].mode) == (
                False,
                4,
            )
            factory2 = dev.make_subprotocol_message_set()
            factory2.power = False
            factory2.mode = 4
            loop.call_soon_threadsafe.reset_mock()
            dev.build_send(factory2)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            factory2.target_temperature = 25.0
            dev.build_send(factory2)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert (send.call_args.args[0].power, send.call_args.args[0].mode) == (
                False,
                4,
            )

            # Reconnect reverts unconfirmed optimistic heating on 23096633.
            dev.process_message(self._response(off_cool))
            loop.call_soon_threadsafe.reset_mock()
            dev.set_attribute(DeviceAttributes.mode, 4)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            dev.close_socket()
            writer_c = Mock()
            dev._writer = writer_c
            dev._stream_loop = loop
            dev.set_attribute(DeviceAttributes.fresh_air_power, False)
            dev.set_attribute(DeviceAttributes.fresh_air_exhaust_power, False)
            for queued_cb, *queued_args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                queued_cb(*queued_args)
            loop.call_soon_threadsafe.reset_mock()
            dev.set_target_temperature(22.0, mode=None)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert (send.call_args.args[0].power, send.call_args.args[0].mode) == (
                False,
                2,
            )

            # Neon #5: off-loop mode change updates B5 capability temp limits.
            dev._capabilities = {
                "temperature": {
                    "cool": {"min": 17.0, "max": 30.0},
                    "heat": {"min": 16.0, "max": 28.0},
                },
            }
            dev.process_message(self._response(cool))
            updates: list[dict[str, object]] = []
            dev.register_update(updates.append)
            loop.call_soon_threadsafe.reset_mock()
            dev.set_attribute(DeviceAttributes.mode, 4)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert dev.attributes[DeviceAttributes.min_temperature] == 16.0
            assert dev.attributes[DeviceAttributes.max_temperature] == 28.0
            assert any(u.get("min_temperature") == 16.0 for u in updates)

            # Non-preservation BB model leaving DRY still marks fan_speed explicit.
            other = self._make_device("23096633", 8)
            other._used_subprotocol = True
            other._attributes[DeviceAttributes.mode] = 3
            with patch.object(other, "build_send") as other_send:
                other.set_attribute(DeviceAttributes.mode, 4)
                assert (
                    DeviceAttributes.fan_speed.value
                    in other_send.call_args.args[0].explicit_fields
                )
                other._attributes[DeviceAttributes.mode] = 3
                other.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                assert (
                    DeviceAttributes.fan_speed.value
                    in other_send.call_args.args[0].explicit_fields
                )

            # Empty aux_updates in emit_aux_updates is a safe no-op.
            no_updates: list[dict[str, object]] = []
            dev.register_update(no_updates.append)
            with patch.object(
                dev,
                "build_send",
                side_effect=lambda _cmd, *, on_sent=None: (
                    on_sent() if on_sent is not None else None
                ),
            ):
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            assert not no_updates

    def test_bb_r3_cloud_overlap_eager_race_and_reject_lan(self) -> None:
        """Cover overlapping cloud failures, eager tasks, races, and reject_lan."""
        device = self._make_device("23096633", 1)
        device.set_cloud_only(True)
        device._is_run = True
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[6] = 0x00
        full[7] = 0x80
        full[11] = 0x00  # cool
        full[51] = 0x41
        full[52] = 60
        device.process_message(self._response(full))

        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)
        device._loop = loop

        def drain_loop() -> None:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)

        try:
            # Astra #2: overlapping failures in submission order do not resurrect.
            gates: list[asyncio.Event] = []
            started: list[threading.Event] = []

            def reset_ordered_cloud(count: int) -> None:
                gates.clear()
                started.clear()
                for _ in range(count):
                    gates.append(asyncio.Event())
                    started.append(threading.Event())
                idx = 0

                async def ordered_fail(_data: bytes) -> bytes | None:
                    nonlocal idx
                    mine = idx
                    idx += 1
                    started[mine].set()
                    await gates[mine].wait()
                    raise SocketException(f"fail {mine}")

                device.set_cloud_send_factory(ordered_fail)

            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                reset_ordered_cloud(2)
                device.set_attribute(DeviceAttributes.mode, 4)
                assert started[0].wait(timeout=2)
                device.set_attribute(DeviceAttributes.mode, 3)
                assert started[1].wait(timeout=2)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert device.attributes[DeviceAttributes.power] is False
                assert device.attributes[DeviceAttributes.mode] == 2

                reset_ordered_cloud(2)
                device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
                assert started[0].wait(timeout=2)
                device.set_attribute(DeviceAttributes.fresh_air_mode, "low")
                assert started[1].wait(timeout=2)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert not device._bb_fresh_air_pending.entries

                reset_ordered_cloud(2)
                device.set_attribute(DeviceAttributes.aux_heating, True)
                assert started[0].wait(timeout=2)
                device.set_attribute(DeviceAttributes.aux_heating, False)
                assert started[1].wait(timeout=2)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert not device._bb_aux_heating_pending.entries
                # Late rollback_seq after confirmation/clear is a safe no-op.
                device._bb_aux_heating_pending.rollback_seq("ptc", 999)

                # Failing power=False restores cleared pending mode on cloud fail.
                device.reset_init_query()
                device.process_message(self._response(full))
                power_calls = 0

                async def mode_ok_power_fail(_data: bytes) -> bytes | None:
                    nonlocal power_calls
                    power_calls += 1
                    if power_calls == 2:
                        raise SocketException("power off failed")
                    return None

                device.set_cloud_send_factory(mode_ok_power_fail)
                device.set_attribute(DeviceAttributes.mode, 4)
                drain_loop()
                device.set_attribute(DeviceAttributes.power, False)
                drain_loop()
                assert device.attributes[DeviceAttributes.power] is True
                assert device._pending_mode_state[DeviceAttributes.mode][0] == 4
                # Also cover power=False without prior pending mode.
                device.reset_init_query()
                device.process_message(self._response(full))
                device.set_attribute(DeviceAttributes.power, False)
                drain_loop()

                # Neon #3.2: aux_heat succeeds, failing off restores aux_heat.
                device.process_message(self._response(full))
                ok_then_fail = 0

                async def aux_ok_then_fail(_data: bytes) -> bytes | None:
                    nonlocal ok_then_fail
                    ok_then_fail += 1
                    if ok_then_fail == 2:
                        raise SocketException("off failed")
                    return None

                device.set_cloud_send_factory(aux_ok_then_fail)
                device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                drain_loop()
                device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
                drain_loop()
                assert device.attributes[DeviceAttributes.aux_heating] is True
                assert device.attributes[DeviceAttributes.aux_heat_mode] == "aux_heat"
                assert device.attributes[DeviceAttributes.mode] == 4

                # Neon #4.1: stale power/mode + real aux_heating status during
                # in-flight mode=4 failure must preserve real aux_heating.
                device.reset_init_query()
                device.process_message(self._response(full))
                reset_ordered_cloud(1)
                device.set_attribute(DeviceAttributes.mode, 4)
                assert started[0].wait(timeout=2)
                aux_on = bytearray(full)
                aux_on[7] = 0x40
                device.process_message(self._response(aux_on))
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                assert device.attributes[DeviceAttributes.power] is False
                assert device.attributes[DeviceAttributes.mode] == 2
                assert device.attributes[DeviceAttributes.aux_heating] is True
                assert device.attributes[DeviceAttributes.aux_heat_mode] == "aux_heat"

                # Astra #3: eager_task_factory immediate failure rolls back.
                async def eager_fail_test() -> None:
                    cur_loop = asyncio.get_running_loop()
                    old_factory = cur_loop.get_task_factory()
                    cur_loop.set_task_factory(asyncio.eager_task_factory)
                    device._loop = cur_loop
                    try:

                        async def boom(_data: bytes) -> bytes | None:
                            raise SocketException("eager boom")

                        device.set_cloud_send_factory(boom)
                        device.process_message(self._response(full))
                        device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                        await asyncio.sleep(0)
                    finally:
                        cur_loop.set_task_factory(old_factory)

                asyncio.run_coroutine_threadsafe(eager_fail_test(), loop).result(
                    timeout=2,
                )
                device._loop = loop
                assert device.attributes[DeviceAttributes.power] is False
                assert device.attributes[DeviceAttributes.mode] == 2
                assert device.attributes[DeviceAttributes.aux_heating] is False
                assert device.attributes[DeviceAttributes.aux_heat_mode] == "off"

                # Neon #4.3: rollback_cloud racing while emit_aux_updates is
                # paused outside the lock cannot overwrite restored attributes.
                entered_update = threading.Event()
                resume_update = threading.Event()
                update_calls: list[dict[str, object]] = []

                def pausing_update(status: dict[str, object]) -> None:
                    update_calls.append(status)
                    if "aux_heat_mode" in status and not entered_update.is_set():
                        entered_update.set()
                        resume_update.wait(timeout=2)

                device.register_update(pausing_update)
                reset_ordered_cloud(1)
                device.reset_init_query()
                device.process_message(self._response(full))
                setter_done = threading.Event()

                def call_aux() -> None:
                    try:
                        device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                    finally:
                        setter_done.set()

                aux_thread = threading.Thread(target=call_aux)
                aux_thread.start()
                assert entered_update.wait(timeout=2)
                assert started[0].wait(timeout=2)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                resume_update.set()
                aux_thread.join(timeout=2)
                assert setter_done.is_set()
                assert device.attributes[DeviceAttributes.power] is False
                assert device.attributes[DeviceAttributes.mode] == 2
                assert device.attributes[DeviceAttributes.aux_heating] is False
                assert device.attributes[DeviceAttributes.aux_heat_mode] == "off"
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_r3_thread_local_reject_lan_and_sync_guards(self) -> None:
        """Cover thread-local writerless guard, reject_lan race, and sync guards."""
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)
        try:
            # Neon #1.1: _writerless_bb_local does not poison another thread.
            live = self._make_device("23096633", 1)
            live._reader = Mock()
            live._writer = Mock()
            live._stream_loop = loop
            live._writerless_bb_local.active = True
            other_err: list[Exception] = []

            def other_thread_query() -> None:
                try:
                    with patch.object(live, "send_message"):
                        live.build_send(SubProtocolQuery11(3), query=True)
                except Exception as exc:  # noqa: BLE001
                    other_err.append(exc)

            t = threading.Thread(target=other_thread_query)
            t.start()
            t.join(timeout=2)
            assert not other_err

            # Astra #7 / Neon #1.2: connect() during PacketBuilder.finalize()
            # cannot bypass reject_lan.
            offline = self._make_device("23096633", 1)
            offline_cmd = SubProtocolAuxHeatingSet(ProtocolVersion.V1, True)
            with (
                patch("midealan.device.PacketBuilder.finalize") as finalize,
                patch.object(offline, "send_message") as send_lan,
                patch.object(offline, "send_message_tls") as send_tls,
            ):

                def connect_on_finalize() -> bytes:
                    offline._reader = Mock()
                    offline._writer = Mock()
                    return b"\x00"

                finalize.side_effect = connect_on_finalize
                with pytest.raises(SocketException, match="Connection changed"):
                    offline.build_send(offline_cmd)
                send_lan.assert_not_called()
                send_tls.assert_not_called()

            # Non-blocking #1 & #2: single-control cloud_failed suppresses on_sent
            # and synchronous writer mismatch raises SocketException.
            device = self._make_device("23096633", 1)
            device.set_cloud_only(True)
            device._is_run = True
            device._loop = loop
            single_cb = Mock()

            def sync_single_fail(
                _dev: MideaDevice,
                _cmd: object,
                _query: bool,
                _on_sent: Callable[[], None] | None,
                *,
                lan_only: bool = False,
                reject_lan: bool = False,
                on_cloud_error: Callable[[], None] | None = None,
            ) -> None:
                del lan_only, reject_lan
                assert on_cloud_error is not None
                on_cloud_error()

            with patch.object(
                MideaDevice,
                "_build_send",
                autospec=True,
                side_effect=sync_single_fail,
            ):
                device.build_send(
                    SubProtocolAuxHeatingSet(ProtocolVersion.V1, True),
                    on_sent=single_cb,
                )
            single_cb.assert_not_called()

            with pytest.raises(SocketException, match="Connection changed"):
                live._send_bb_state(
                    Mock(),
                    live.make_subprotocol_message_set(),
                    False,
                    None,
                )
            with pytest.raises(SocketException, match="Connection changed"):
                live._send_bb_single_control(
                    Mock(),
                    SubProtocolAuxHeatingSet(ProtocolVersion.V1, True),
                    False,
                    None,
                )
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_r4_cross_path_airflow_and_reuse(self) -> None:
        """Cover R4 PTC supersede, explicit aux_heating, airflow, and reuse."""
        # Astra/Neon #1: C0/02 PTC off supersedes pending aux_heat_mode.
        dev = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop = Mock()
        dev._writer = writer
        dev._stream_loop = loop
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[6] = 0x01
        full[7] = 0x80
        full[11] = 0x03  # heat
        full[51] = 0x41
        full[52] = 60
        dev.process_message(self._response(full))
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            dev.set_attribute(DeviceAttributes.aux_heating, False)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            dev.process_message(self._response(full))
            assert dev.attributes[DeviceAttributes.aux_heating] is False
            assert dev.attributes[DeviceAttributes.aux_heat_mode] == "off"
            loop.call_soon_threadsafe.reset_mock()
            dev.set_target_temperature(25.0, mode=None)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert send.call_args.args[0].body[7] == 0x80

            # Astra/Neon #2: queued aux_heating=False overrides aux_heat_mode.
            std = self._make_device("22396713", 1)
            std._writer = writer
            std._stream_loop = loop
            initial = bytearray(30)
            initial[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
            initial[21:23] = bytes((1, 20))
            std.process_message(self._response(initial))
            std._attributes[DeviceAttributes.power] = True
            std._attributes[DeviceAttributes.mode] = 4
            std._attributes[DeviceAttributes.aux_heating] = False
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            std.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            std.set_attribute(DeviceAttributes.aux_heating, False)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            assert [c.args[0].body[7] for c in send.call_args_list] == [0x40, 0x80]

            # Astra/Neon #3: airflow-only models defer and merge mode/aux state.
            for model in ("22396559", "22396563", "22396569"):
                af = self._make_device(model, 1)
                af._writer = writer
                af._stream_loop = loop
                af._attributes[DeviceAttributes.power] = True
                af._attributes[DeviceAttributes.mode] = 4
                af._attributes[DeviceAttributes.aux_heating] = True
                loop.call_soon_threadsafe.reset_mock()
                send.reset_mock()
                af.set_attribute(DeviceAttributes.aux_heat_mode, "off")
                af.set_target_temperature(25.0, mode=None)
                for cb, *args in [
                    call.args for call in loop.call_soon_threadsafe.call_args_list
                ]:
                    cb(*args)
                assert [c.args[0].body[7] for c in send.call_args_list] == [0x80, 0x80]

                af._attributes[DeviceAttributes.mode] = 3
                af._attributes[DeviceAttributes.fan_speed] = 40
                af._pending_mode_state.clear()
                loop.call_soon_threadsafe.reset_mock()
                send.reset_mock()
                af.set_attribute(DeviceAttributes.mode, 4)
                cb, *args = loop.call_soon_threadsafe.call_args.args
                cb(*args)
                assert send.call_args.args[0].fan_speed == 102

                af.reset_init_query()
                af._attributes[DeviceAttributes.power] = False
                af._attributes[DeviceAttributes.mode] = 2
                af.set_attribute(DeviceAttributes.mode, 4)
                af.close_socket()
                assert af.attributes[DeviceAttributes.power] is False
                assert af.attributes[DeviceAttributes.mode] == 2

            # Astra #6: queued heat -> cool refreshes capability limits to cool.
            dev._capabilities = {
                "temperature": {
                    "cool": {"min": 17.0, "max": 30.0},
                    "heat": {"min": 16.0, "max": 28.0},
                },
            }
            cool = bytearray(full)
            cool[6] = 0x00
            cool[11] = 0x00
            dev.reset_init_query()
            dev.process_message(self._response(cool))
            loop.call_soon_threadsafe.reset_mock()
            dev.set_attribute(DeviceAttributes.mode, 4)
            dev.set_attribute(DeviceAttributes.mode, 2)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            assert dev.attributes[DeviceAttributes.mode] == 2
            assert dev.attributes[DeviceAttributes.min_temperature] == 17.0
            assert dev.attributes[DeviceAttributes.max_temperature] == 30.0

            # Astra #7: reusing a factory command off-loop sends [4, 3].
            loop.call_soon_threadsafe.reset_mock()
            send.reset_mock()
            reused = dev.make_subprotocol_message_set()
            reused.mode = 4
            dev.build_send(reused)
            reused.mode = 3
            dev.build_send(reused)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            assert [c.args[0].mode for c in send.call_args_list] == [4, 3]

            # Neon non-blocking #2: single-control inherit_speed does not mutate
            # the caller's SubProtocolFreshAirSet.
            fa_cmd = SubProtocolFreshAirSet(
                ProtocolVersion.V1,
                True,
                10,
                exhaust=False,
                inherit_speed=True,
            )
            loop.call_soon_threadsafe.reset_mock()
            dev.build_send(fa_cmd)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)
            assert fa_cmd.speed == 10

            # Also cover MessageSubProtocolSet with factory_snapshot=None.
            bare = MessageSubProtocolSet(ProtocolVersion.V1)
            bare.bb_airflow = True
            loop.call_soon_threadsafe.reset_mock()
            dev.build_send(bare)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            cb(*args)

    def test_bb_r4_power_off_and_exhaust_history_rollbacks(self) -> None:
        """Cover R4 overlapping power-off, exhaust prune, and rollback updates."""
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)

        def drain_loop() -> None:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)

        try:
            dev = self._make_bb_legacy_device("23096633", 1)
            dev.set_cloud_only(True)
            dev._is_run = True
            dev._loop = loop
            dev._capabilities = {
                "temperature": {
                    "cool": {"min": 17.0, "max": 30.0},
                    "heat": {"min": 16.0, "max": 28.0},
                },
            }
            full = bytearray(75)
            full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            full[6] = 0x00
            full[7] = 0x80
            full[11] = 0x00  # cool
            full[51] = 0x41
            full[52] = 60

            gates: list[asyncio.Event] = []
            started: list[threading.Event] = []
            outcomes: list[bool] = []

            def setup_cloud(flags: list[bool]) -> None:
                gates.clear()
                started.clear()
                outcomes.clear()
                outcomes.extend(flags)
                for _ in flags:
                    gates.append(asyncio.Event())
                    started.append(threading.Event())
                idx = 0

                async def controlled(_data: bytes) -> bytes | None:
                    nonlocal idx
                    mine = idx
                    idx += 1
                    started[mine].set()
                    await gates[mine].wait()
                    if outcomes[mine]:
                        raise SocketException(f"fail {mine}")
                    return None

                dev.set_cloud_send_factory(controlled)

            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                # Astra #4: heat A -> off B -> fail A -> cool C -> off D -> fail B.
                dev.process_message(self._response(full))
                setup_cloud([True, True, False, False])
                dev.set_attribute(DeviceAttributes.mode, 4)
                assert started[0].wait(timeout=2)
                dev.set_attribute(DeviceAttributes.power, False)
                assert started[1].wait(timeout=2)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.mode, 2)
                assert started[2].wait(timeout=2)
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.power, False)
                assert started[3].wait(timeout=2)
                loop.call_soon_threadsafe(gates[3].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert DeviceAttributes.mode not in dev._pending_mode_state
                assert dev.attributes[DeviceAttributes.mode] == 2

                # Neon #4 Case A: mode=4 [ok] -> mode=1 [fail] -> power=False [ok].
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, True, False])
                dev.set_attribute(DeviceAttributes.mode, 4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.mode, 1)
                assert started[1].wait(timeout=2)
                dev.set_attribute(DeviceAttributes.power, False)
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert DeviceAttributes.mode not in dev._pending_mode_state

                # Neon #4 Case B: mode=4 [ok] -> off [fail] -> off [ok].
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, True, False])
                dev.set_attribute(DeviceAttributes.mode, 4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.power, False)
                assert started[1].wait(timeout=2)
                dev.set_attribute(DeviceAttributes.power, False)
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert DeviceAttributes.mode not in dev._pending_mode_state

                # Neon #4 Case C: mode=4 [ok] -> mode=1 [fail] -> off [fail].
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, True, True])
                dev.set_attribute(DeviceAttributes.mode, 4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.mode, 1)
                assert started[1].wait(timeout=2)
                dev.set_attribute(DeviceAttributes.power, False)
                assert started[2].wait(timeout=2)
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                assert dev._pending_mode_state[DeviceAttributes.mode][0] == 4

                # Astra #5: confirmed exhaust-on prunes older intake history.
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, False, True])
                dev.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.fresh_air_mode, "high")
                assert started[2].wait(timeout=2)
                exhaust_only = bytearray(full)
                exhaust_only[51] = 0x42
                exhaust_only[52] = 0
                exhaust_only[53] = 80
                dev.process_message(self._response(exhaust_only))
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                temp = dev.make_subprotocol_message_set()
                assert temp.body[51] == 0x02

                # Astra #6: cloud heating failure restores limits & notifies.
                dev.reset_init_query()
                dev.process_message(self._response(full))
                updates: list[dict[str, object]] = []
                dev.register_update(updates.append)
                setup_cloud([True])
                dev.set_attribute(DeviceAttributes.mode, 4)
                assert started[0].wait(timeout=2)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                assert dev.attributes[DeviceAttributes.mode] == 2
                assert dev.attributes[DeviceAttributes.min_temperature] == 17.0
                assert dev.attributes[DeviceAttributes.max_temperature] == 30.0
                assert any(
                    u.get("mode") == 2 and u.get("min_temperature") == 17.0
                    for u in updates
                )

                # Neon #1 cloud rollback on C0/02 PTC off restores aux_heat_mode.
                setup_cloud([False, True])
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.aux_heating, False)
                assert started[1].wait(timeout=2)
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert dev.attributes[DeviceAttributes.aux_heating] is True
                assert dev.attributes[DeviceAttributes.aux_heat_mode] == "aux_heat"
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_r5_fallback_power_off_exhaust_and_dispatch_errors(self) -> None:
        """Cover R5 cloud fallback, power-off/exhaust history, limits, errors."""
        # Astra P1 #1 / Neon P2 #1: on-loop socketless cloud fallback
        # (cloud_only=False) commits pending intent, cache, limits, and on_sent.
        fallback_frames: list[bytes] = []

        async def run_on_loop_fallback() -> None:
            dev = self._make_bb_legacy_device("23096633", 1)
            dev._capabilities = {
                "temperature": {
                    "cool": {"min": 17.0, "max": 30.0},
                    "heat": {"min": 16.0, "max": 28.0},
                },
            }
            full = bytearray(75)
            full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            full[6] = 0x00
            full[7] = 0x80
            full[11] = 0x00
            full[51] = 0x40
            full[52] = 0
            dev.process_message(self._response(full))
            updates: list[dict[str, object]] = []
            dev.register_update(updates.append)

            async def ok_cloud(data: bytes) -> bytes | None:
                fallback_frames.append(data)
                return None

            dev.set_cloud_send_factory(ok_cloud)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                dev.set_attribute(DeviceAttributes.fresh_air_mode, "high")
                await asyncio.sleep(0)
                dev.set_attribute(DeviceAttributes.mode, 4)
                await asyncio.sleep(0)
                dev.set_target_temperature(24.0, mode=None)
                await asyncio.sleep(0)
                temp_body = fallback_frames[-1][10:-1]
                assert temp_body[6] & 0x01
                assert temp_body[11] == 0x03
                assert temp_body[51:54] == b"\x01\x50\x00"
                assert dev.attributes[DeviceAttributes.min_temperature] == 16.0
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                await asyncio.sleep(0)
                assert dev.attributes[DeviceAttributes.aux_heat_mode] == "aux_heat"
                assert any(u.get("aux_heat_mode") == "aux_heat" for u in updates)

        asyncio.run(run_on_loop_fallback())

        # Astra P2 #6: subscriber exception during reply dispatch must not roll
        # back a cloud write that already reached the transport.
        async def run_subscriber_error() -> None:
            dev = self._make_bb_legacy_device("23096633", 1)
            dev.set_cloud_only(True)
            dev._is_run = True
            full = bytearray(75)
            full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            full[51] = 0x41
            full[52] = 60
            dev.process_message(self._response(full))

            def bad_subscriber(_status: dict[str, object]) -> None:
                raise RuntimeError("subscriber boom")

            dev.register_update(bad_subscriber)

            async def reply_cloud(_data: bytes) -> bytes | None:
                return b"\xaa\x00"

            dev.set_cloud_send_factory(reply_cloud)
            with (
                patch("midealan.devices.ac.time.monotonic", return_value=100.0),
                patch.object(
                    dev,
                    "_dispatch_decoded_message",
                    side_effect=RuntimeError("subscriber boom"),
                ),
            ):
                dev.set_attribute(DeviceAttributes.fresh_air_power, False)
                await asyncio.sleep(0)
                assert dev._bb_fresh_air_pending.entries[False][0] == (False, 60)

        asyncio.run(run_subscriber_error())

    def test_bb_r5_power_off_exhaust_factory_and_limits(self) -> None:
        """Cover R5 power-off/exhaust history, factory PTC, and limit sync."""
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)

        def drain_loop() -> None:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)

        try:
            dev = self._make_device("23096633", 1)
            dev.set_cloud_only(True)
            dev._is_run = True
            dev._loop = loop
            dev._capabilities = {
                "temperature": {
                    "cool": {"min": 17.0, "max": 30.0},
                    "heat": {"min": 16.0, "max": 28.0},
                },
            }
            full = bytearray(75)
            full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
            full[6] = 0x00
            full[7] = 0x80
            full[11] = 0x00
            full[51] = 0x41
            full[52] = 60

            gates: list[asyncio.Event] = []
            started: list[threading.Event] = []
            outcomes: list[bool] = []

            def setup_cloud(flags: list[bool]) -> None:
                gates.clear()
                started.clear()
                outcomes.clear()
                outcomes.extend(flags)
                for _ in flags:
                    gates.append(asyncio.Event())
                    started.append(threading.Event())
                idx = 0

                async def controlled(_data: bytes) -> bytes | None:
                    nonlocal idx
                    mine = idx
                    idx += 1
                    started[mine].set()
                    await gates[mine].wait()
                    if outcomes[mine]:
                        raise SocketException(f"fail {mine}")
                    return None

                dev.set_cloud_send_factory(controlled)

            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                # Astra P1 #2 / Neon P2 #2: heat -> off B -> off C -> B fail -> C fail.
                dev.process_message(self._response(full))
                setup_cloud([False, True, True])
                dev.set_attribute(DeviceAttributes.mode, 4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.power, False)
                assert started[1].wait(timeout=2)
                dev.set_attribute(DeviceAttributes.power, False)
                assert started[2].wait(timeout=2)
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                assert dev.attributes[DeviceAttributes.power] is True
                assert dev._pending_mode_state[DeviceAttributes.mode][0] == 4

                # heat -> off [ok] -> auto [fail] must not resurrect pending heat.
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, False, True])
                dev.set_attribute(DeviceAttributes.mode, 4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.power, False)
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.mode, 1)
                assert started[2].wait(timeout=2)
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                assert DeviceAttributes.mode not in dev._pending_mode_state
                dev.process_message(self._response(full))
                assert dev.attributes[DeviceAttributes.mode] == 2

                # Confirming power=False clears suppressed mode history.
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, False])
                dev.set_attribute(DeviceAttributes.mode, 4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.power, False)
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                dev.process_message(self._response(full))
                assert DeviceAttributes.mode not in dev._bb_field_history

                # Astra P1 #3: hidden exhaust-on confirmation prunes intake history.
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, False, True])
                dev.set_attribute(DeviceAttributes.fresh_air_mode, "medium")
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.fresh_air_exhaust_power, False)
                assert started[2].wait(timeout=2)
                exhaust_only = bytearray(full)
                exhaust_only[51] = 0x42
                exhaust_only[52] = 60
                exhaust_only[53] = 80
                dev.process_message(self._response(exhaust_only))
                loop.call_soon_threadsafe(gates[2].set)
                drain_loop()
                assert dev.make_subprotocol_message_set().body[51] == 0x02

                # Astra P2 #4: direct factory PTC off records aux_heat_mode="off".
                dev.reset_init_query()
                dev.process_message(self._response(full))
                setup_cloud([False, False])
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                ptc_off = dev.make_subprotocol_message_set()
                ptc_off.aux_heating = False
                dev.build_send(ptc_off)
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert dev.attributes[DeviceAttributes.aux_heating] is False
                assert dev.attributes[DeviceAttributes.aux_heat_mode] == "off"

                # Neon P2 #3: single-control PTC supersede emits update_all().
                updates: list[dict[str, object]] = []
                dev.register_update(updates.append)
                setup_cloud([False, False])
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                dev.set_attribute(DeviceAttributes.aux_heating, False)
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert any(
                    u.get("aux_heating") is False and u.get("aux_heat_mode") == "off"
                    for u in updates
                )

                # Astra P2 #5: aux_heat_mode, set_target_temperature(t, mode=4),
                # and reset_init_query() refresh and publish temperature limits.
                dev.reset_init_query()
                dev.process_message(self._response(full))
                updates.clear()
                setup_cloud([False])
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                assert dev.attributes[DeviceAttributes.min_temperature] == 16.0
                dev.reset_init_query()
                assert dev.attributes[DeviceAttributes.mode] == 2
                assert dev.attributes[DeviceAttributes.min_temperature] == 17.0
                assert any(u.get("min_temperature") == 17.0 for u in updates)
                dev.process_message(self._response(full))
                setup_cloud([False])
                dev.set_target_temperature(23.0, mode=4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                assert dev.attributes[DeviceAttributes.min_temperature] == 16.0
                assert any(u.get("min_temperature") == 16.0 for u in updates)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_r6_exhaust_stale_mode_lan_handoff_and_guards(self) -> None:
        """Cover R6 exhaust prune, stale mode, LAN handoff, and teardown."""
        # Astra/Neon #1: confirming newer exhaust-on prunes older off/silent.
        dev = self._make_device("23096633", 1)
        writer = Mock()
        loop_mock = Mock()
        dev._writer = writer
        dev._stream_loop = loop_mock
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[6] = 0x01
        full[7] = 0x80
        full[11] = 0x00  # cool
        full[51] = 0x42
        full[52] = 60
        full[53] = 100
        dev.process_message(self._response(full))
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ),
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            for first_attr, first_val in (
                (DeviceAttributes.fresh_air_exhaust_power, False),
                (DeviceAttributes.fresh_air_exhaust_mode, "silent"),
            ):
                dev.process_message(self._response(full))
                loop_mock.call_soon_threadsafe.reset_mock()
                dev.set_attribute(first_attr, first_val)
                dev.set_attribute(DeviceAttributes.fresh_air_exhaust_mode, "high")
                for cb, *args in [
                    call.args for call in loop_mock.call_soon_threadsafe.call_args_list
                ]:
                    cb(*args)
                confirmed = bytearray(full)
                confirmed[53] = 80
                dev.process_message(self._response(confirmed))
                temp = dev.make_subprotocol_message_set()
                assert temp.body[51:54] == b"\x02\x3c\x50"

        # Astra P2 #4: non-BB AC stale C0 with fan/dry/aux must not break rollback.
        legacy = self._make_device("12345678", 1)
        legacy._attributes[DeviceAttributes.power] = False
        legacy._attributes[DeviceAttributes.mode] = 2

        def stale_then_fail(_cmd: object) -> None:
            stale = bytearray(32)
            stale[0] = 0xC0
            stale[1] = 0x02  # cool, power off
            stale[2] = 0x00
            stale[3] = 60
            stale[9] = 0x04
            legacy.process_message(self._response(stale))
            raise SocketException("send failed")

        with (
            patch.object(legacy, "build_send", side_effect=stale_then_fail),
            pytest.raises(SocketException, match="send failed"),
        ):
            legacy.set_attribute(DeviceAttributes.mode, 4)
        assert legacy.attributes[DeviceAttributes.power] is False
        assert legacy.attributes[DeviceAttributes.mode] == 2

        # Astra P2 #5 / Neon P2 #2: dispatch failure resolves reply_future=None.
        async def run_malformed_cloud_reply() -> None:
            cdev = self._make_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True

            async def corrupt_reply(_data: bytes) -> bytes | None:
                return b"\xaa\x01\x02"

            cdev.set_cloud_send_factory(corrupt_reply)
            with patch.object(
                cdev,
                "_dispatch_decoded_message",
                side_effect=ValueError("bad frame"),
            ):
                cdev.build_send(SubProtocolQuery11(3), query=True)
                fut = cdev._cloud_reply_future
                assert fut is not None
                result = await fut
                assert result is None

        asyncio.run(run_malformed_cloud_reply())

        # Astra P1 #3: connect() invalidates fallback replies and clears baseline.
        async def run_lan_handoff() -> None:
            hdev = self._make_device("23096633", 1)
            hdev._is_run = True
            gate = asyncio.Event()

            async def slow_cloud(_data: bytes) -> bytes | None:
                await gate.wait()
                return b"\xaa\x01"

            hdev.set_cloud_send_factory(slow_cloud)
            hdev._bb_unconfirmed_baseline[DeviceAttributes.mode] = 2
            hdev._attributes[DeviceAttributes.mode] = 4
            hdev._pending_mode_state[DeviceAttributes.mode] = (4, 100.0)
            hdev._bb_field_history[DeviceAttributes.mode] = [(4, 100.0, 1)]
            hdev.build_send(SubProtocolQuery11(3), query=True)
            old_gen = hdev._cloud_send_generation
            fake_reader = Mock()
            fake_writer = Mock()
            with (
                patch(
                    "midealan.device.asyncio.open_connection",
                    return_value=(fake_reader, fake_writer),
                ),
                patch.object(hdev, "authenticate", return_value=None),
                patch.object(hdev, "authenticate_tls", return_value=None),
            ):
                await hdev.connect(check_protocol=False)
            assert hdev._cloud_send_generation > old_gen
            assert hdev.attributes[DeviceAttributes.mode] == 2
            assert not hdev._pending_mode_state
            gate.set()
            await asyncio.sleep(0)
            assert not hdev._bb_fresh_air_pending.state_known

        asyncio.run(run_lan_handoff())

        # Astra P1 #2 & P2 #6: stale X11 preserves suppressed mode history across
        # power-off failure, and raising limit subscriber cannot block close_socket.
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        ready.wait(timeout=2)

        def drain_loop() -> None:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)

        try:
            cdev = self._make_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True
            cdev._loop = loop
            cdev._capabilities = {
                "temperature": {
                    "cool": {"min": 17.0, "max": 30.0},
                    "heat": {"min": 16.0, "max": 28.0},
                },
            }
            cdev.process_message(self._response(full))
            gates = [asyncio.Event(), asyncio.Event()]
            started = [threading.Event(), threading.Event()]
            flags = [False, True]
            idx = 0

            async def controlled(_data: bytes) -> bytes | None:
                nonlocal idx
                mine = idx
                idx += 1
                started[mine].set()
                await gates[mine].wait()
                if flags[mine]:
                    raise SocketException(f"fail {mine}")
                return None

            cdev.set_cloud_send_factory(controlled)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                cdev.set_attribute(DeviceAttributes.mode, 4)
                loop.call_soon_threadsafe(gates[0].set)
                drain_loop()
                cdev.set_attribute(DeviceAttributes.power, False)
                assert started[1].wait(timeout=2)
                cdev.process_message(self._response(full))
                loop.call_soon_threadsafe(gates[1].set)
                drain_loop()
                assert cdev.attributes[DeviceAttributes.power] is True
                assert cdev.attributes[DeviceAttributes.mode] == 4
                assert cdev.attributes[DeviceAttributes.min_temperature] == 16.0

            # Raising subscriber during close_socket() still closes writer.
            detached_writer = Mock()
            cdev._writer = detached_writer
            cdev._available = True

            def raising_subscriber(status: dict[str, object]) -> None:
                if "min_temperature" in status:
                    raise RuntimeError("boom on reset")

            cdev.register_update(raising_subscriber)
            cdev.close_socket()
            detached_writer.close.assert_called_once()
            assert cdev._available is False
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_bb_r7_power_on_short_frame_replace_writer_and_cancel(self) -> None:
        """Cover R7 power-on reactivate, short cloud reply, replace, cancel."""
        # Astra P1 #1: HEAT -> OFF -> ON -> stale OFF/COOL X11 -> temp keeps HEAT.
        dev = self._make_bb_legacy_device("23096633", 1)
        writer = Mock()
        loop_mock = Mock()
        dev._writer = writer
        dev._stream_loop = loop_mock
        off_cool = bytearray(75)
        off_cool[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        off_cool[6] = 0x00
        off_cool[7] = 0x80
        off_cool[11] = 0x00  # cool
        off_cool[51] = 0x41
        off_cool[52] = 60
        dev.process_message(self._response(off_cool))
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.set_attribute(DeviceAttributes.mode, 4)
            dev.set_attribute(DeviceAttributes.power, False)
            dev.set_attribute(DeviceAttributes.power, True)
            for cb, *args in [
                call.args for call in loop_mock.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            dev.process_message(self._response(off_cool))
            loop_mock.call_soon_threadsafe.reset_mock()
            dev.set_target_temperature(23.0, mode=None)
            cb, *args = loop_mock.call_soon_threadsafe.call_args.args
            cb(*args)
            pairs = [(c.args[0].power, c.args[0].body[11]) for c in send.call_args_list]
            assert pairs == [(True, 3), (False, 3), (True, 3), (True, 3)]

        # Astra P2 #2: real decoder short frame b"\xaa\x01\x02" yields None and
        # does not mark cloud link live.
        async def run_real_short_cloud_reply() -> None:
            cdev = self._make_bb_legacy_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True

            async def short_reply(_data: bytes) -> bytes | None:
                return b"\xaa\x01\x02"

            cdev.set_cloud_send_factory(short_reply)
            cdev.build_send(SubProtocolQuery11(3), query=True)
            fut = cdev._cloud_reply_future
            assert fut is not None
            assert await fut is None
            assert cdev._last_cloud_reply == 0.0

        asyncio.run(run_real_short_cloud_reply())

        # Astra P2 #3 & P2 #5: replacing live writer A with B resets pending mode
        # and notifies subscribers of restored baseline attributes + limits.
        async def run_replace_writer_and_notify() -> None:
            hdev = self._make_bb_legacy_device("23096633", 1)
            hdev._is_run = True
            hdev._writer = Mock()
            hdev._reader = Mock()
            hdev._capabilities = {
                "temperature": {
                    "cool": {"min": 17.0, "max": 30.0},
                    "heat": {"min": 16.0, "max": 28.0},
                },
            }
            hdev.process_message(self._response(off_cool))
            hdev._bb_unconfirmed_baseline = {
                DeviceAttributes.power: False,
                DeviceAttributes.mode: 2,
                DeviceAttributes.aux_heating: False,
                DeviceAttributes.aux_heat_mode: "off",
            }
            hdev._attributes[DeviceAttributes.power] = True
            hdev._attributes[DeviceAttributes.mode] = 4
            hdev._attributes[DeviceAttributes.aux_heating] = True
            hdev._attributes[DeviceAttributes.aux_heat_mode] = "aux_heat"
            hdev._attributes[DeviceAttributes.min_temperature] = 16.0
            hdev._pending_mode_state[DeviceAttributes.mode] = (4, 100.0)
            hdev._bb_field_history[DeviceAttributes.mode] = [(4, 100.0, 1)]
            updates: list[dict[str, object]] = []
            hdev.register_update(updates.append)
            with (
                patch(
                    "midealan.device.asyncio.open_connection",
                    return_value=(Mock(), Mock()),
                ),
                patch.object(hdev, "authenticate", return_value=None),
                patch.object(hdev, "authenticate_tls", return_value=None),
            ):
                await hdev.connect(check_protocol=False)
            assert hdev.attributes[DeviceAttributes.power] is False
            assert hdev.attributes[DeviceAttributes.mode] == 2
            assert hdev.attributes[DeviceAttributes.aux_heating] is False
            assert not hdev._pending_mode_state
            assert any(
                u.get("power") is False
                and u.get("mode") == 2
                and u.get("aux_heating") is False
                and u.get("aux_heat_mode") == "off"
                and u.get("min_temperature") == 17.0
                for u in updates
            )

        asyncio.run(run_replace_writer_and_notify())

        # Astra P2 #4 & Neon R7 non-blocking: CancelledError rolls back cloud
        # heat, and a raising subscriber during rollback cannot mask cleanup.
        async def run_cancelled_cloud_send() -> None:
            cdev = self._make_bb_legacy_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True
            cdev.process_message(self._response(off_cool))

            def raising_on_revert(status: dict[str, object]) -> None:
                if status.get("mode") == 2:
                    raise RuntimeError("subscriber boom on rollback")

            cdev.register_update(raising_on_revert)

            async def cancel_coro(_data: bytes) -> bytes | None:
                raise asyncio.CancelledError

            cdev.set_cloud_send_factory(cancel_coro)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                cdev.set_attribute(DeviceAttributes.mode, 4)
                await asyncio.sleep(0)
            assert cdev.attributes[DeviceAttributes.power] is False
            assert cdev.attributes[DeviceAttributes.mode] == 2
            assert not cdev._pending_mode_state

        asyncio.run(run_cancelled_cloud_send())

    def test_bb_r8_truncated_bb_and_subscriber_isolation(self) -> None:
        """Cover truncated BB reply rejection and subscriber isolation."""

        # Truncated 1-byte BB reply fails check_protocol probe.
        async def run_truncated_bb_probe() -> None:
            cdev = self._make_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True
            cdev._appliance_query = False
            truncated = bytearray(
                [0xAA, 12, 0xAC, 0, 0, 0, 0, 0, 1, MessageType.query, 0xBB, 0],
            )
            truncated[-1] = (256 - sum(truncated[1:-1])) & 0xFF

            async def send_truncated(_data: bytes) -> bytes | None:
                return bytes(truncated)

            cdev.set_cloud_send_factory(send_truncated)
            with pytest.raises(NoSupportedProtocol):
                await cdev.refresh_status(check_protocol=True)
            assert cdev._last_cloud_reply == 0.0

        asyncio.run(run_truncated_bb_probe())

        # Astra R8 P2 #3: raising subscriber does not close LAN writer or starve
        # later healthy subscribers (on both LAN write and cloud rollback).
        dev = self._make_device("23096633", 1)
        writer = Mock()
        loop_mock = Mock()
        dev._writer = writer
        dev._stream_loop = loop_mock
        dev._capabilities = {
            "temperature": {
                "cool": {"min": 17.0, "max": 30.0},
                "heat": {"min": 16.0, "max": 28.0},
            },
        }
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[6] = 0x00
        full[7] = 0x80
        full[11] = 0x00
        full[51] = 0x41
        full[52] = 60
        dev.process_message(self._response(full))
        healthy_updates: list[dict[str, object]] = []

        def bad_subscriber(status: dict[str, object]) -> None:
            if "min_temperature" in status or "mode" in status:
                raise RuntimeError("subscriber boom")

        dev.register_update(bad_subscriber)
        dev.register_update(healthy_updates.append)
        with (
            patch.object(dev, "close_socket") as close,
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.set_attribute(DeviceAttributes.mode, 4)
            cb, *args = loop_mock.call_soon_threadsafe.call_args.args
            cb(*args)
            send.assert_called_once()
            close.assert_not_called()
            assert dev._pending_mode_state[DeviceAttributes.mode][0] == 4
            assert any(u.get("min_temperature") == 16.0 for u in healthy_updates)

        async def run_cloud_rollback_starvation() -> None:
            cdev = self._make_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True
            cdev._capabilities = dev._capabilities
            cdev.process_message(self._response(full))
            healthy_cloud: list[dict[str, object]] = []
            cdev.register_update(bad_subscriber)
            cdev.register_update(healthy_cloud.append)

            async def fail_coro(_data: bytes) -> bytes | None:
                raise SocketException("cloud boom")

            cdev.set_cloud_send_factory(fail_coro)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                cdev.set_attribute(DeviceAttributes.mode, 4)
                await asyncio.sleep(0)
            assert any(u.get("mode") == 2 for u in healthy_cloud)

        asyncio.run(run_cloud_rollback_starvation())

    def test_bb_truncated_frames_sync_fail_and_generation_guard(self) -> None:
        """Cover BB truncation checks, sync failure rollback, and gen guard."""
        captured = bytes.fromhex(
            "aa5aac00000000000803bb5000ffff1101800000000057663200000000320001"
            "2800007804523266000400000000000000000000000000000000000000413c64"
            "0000002f000001e00000400003002828003000000000000046b7ef",
        )
        off_cool_full = bytearray(captured[10:-1])
        off_cool_full[6] = 0x00
        off_cool_full[7] = 0x80
        off_cool_full[11] = 0x00
        caps: dict[
            str,
            bool | int | list[str] | dict[str, dict[str, float] | bool],
        ] = {
            "temperature": {
                "cool": {"min": 17.0, "max": 30.0},
                "heat": {"min": 16.0, "max": 28.0},
            },
        }

        # Sync cloud factory failure (OSError / CancelledError) rolls back
        # without publishing false optimistic HEAT or holding the state lock.
        def check_sync_fail(exc: BaseException) -> None:
            dev = self._make_device("23096633", 1)
            dev.set_cloud_only(True)
            dev._is_run = True
            dev._loop = Mock()
            dev._capabilities = caps
            dev.process_message(self._response(off_cool_full))
            events: list[dict[str, object]] = []
            unlocked: list[bool] = []

            def probe(status: dict[str, object]) -> None:
                events.append(dict(status))
                result: list[bool] = []

                def try_lock() -> None:
                    got = dev._pending_mode_state_lock.acquire(blocking=False)
                    if got:
                        dev._pending_mode_state_lock.release()
                    result.append(got)

                t = threading.Thread(target=try_lock)
                t.start()
                t.join(timeout=2)
                unlocked.extend(result)

            def sync_boom(_data: bytes) -> Coroutine[object, object, bytes | None]:
                raise exc

            dev.register_update(probe)
            dev.set_cloud_send_factory(sync_boom)
            with (
                patch("midealan.devices.ac.time.monotonic", return_value=100.0),
                pytest.raises(type(exc)),
            ):
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            assert dev.attributes[DeviceAttributes.power] is False
            assert dev.attributes[DeviceAttributes.mode] == 2
            assert not dev._pending_mode_state
            assert not dev._bb_field_history
            assert all(e.get("mode") != 4 for e in events)
            assert all(e.get("min_temperature") != 16.0 for e in events)
            assert all(unlocked)

        check_sync_fail(OSError("sync boom"))
        check_sync_fail(asyncio.CancelledError())

        # Non-BB AC preserves synchronous cloud factory failure propagation.
        async def run_non_bb_sync_fail() -> None:
            ndev = self._make_device("12345678", 1)
            ndev.set_cloud_only(True)
            ndev._is_run = True
            ndev._attributes[DeviceAttributes.power] = False
            ndev._attributes[DeviceAttributes.mode] = 2

            def sync_os_err(_data: bytes) -> Coroutine[object, object, bytes | None]:
                raise OSError("non-bb boom")

            ndev.set_cloud_send_factory(sync_os_err)
            with pytest.raises(OSError, match="non-bb boom"):
                ndev.set_attribute(DeviceAttributes.mode, 4)
            assert ndev.attributes[DeviceAttributes.power] is False
            assert ndev.attributes[DeviceAttributes.mode] == 2
            assert not ndev._pending_mode_state

        asyncio.run(run_non_bb_sync_fail())

        # Truncated BB frames reject across cloud, TLS, and classic LAN.
        async def run_cloud_probe(length: int, msg_type: int) -> None:
            cdev = self._make_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True
            cdev._appliance_query = False
            frame = bytearray(captured[:length])
            if len(frame) > 9:
                frame[9] = msg_type

            async def send_reply(_data: bytes) -> bytes | None:
                return bytes(frame)

            cdev.set_cloud_send_factory(send_reply)
            if length < len(captured):
                with pytest.raises(NoSupportedProtocol):
                    await cdev.refresh_status(check_protocol=True)
                assert cdev._last_cloud_reply == 0.0
                assert cdev._bb_fresh_air_pending.state_known is False
            else:
                await cdev.refresh_status(check_protocol=True)
                assert cdev._last_cloud_reply > 0.0
                assert cdev._bb_fresh_air_pending.state_known is True

        for length, msg_type in (
            (11, 0x03),
            (31, 0x03),
            (32, 0x03),
            (32, 0x04),
            (32, 0x06),
            (67, 0x03),
            (91, 0x03),
        ):
            asyncio.run(run_cloud_probe(length, msg_type))

        for length in (11, 12, 67):
            classic_dev = self._make_device("23096633", 1)
            classic_dev._appliance_query = False
            fake_msg = bytearray(64)
            fake_msg[4] = 56 + 64
            with (
                patch.object(
                    classic_dev,
                    "fetch_v2_message",
                    return_value=([bytes(fake_msg)], b""),
                ),
                patch.object(
                    classic_dev._security,
                    "aes_decrypt",
                    return_value=bytearray(captured[:length]),
                ),
            ):
                assert classic_dev.parse_message(b"raw") == MessageResult.PADDING
            assert classic_dev._bb_fresh_air_pending.state_known is False

        tls_dev = self._make_device("23096633", 1)
        tls_dev._tls_enabled = True
        tls_dev._appliance_query = False
        tls_parsed = Mock(
            msg_type=next(iter(TLS_DATA_TRANSMIT_TYPES)),
            body=captured[:67],
        )
        tls_dev._tls_codec = Mock(decode=Mock(return_value=tls_parsed))
        tls_frame = bytearray(TLS_MIN_FRAME_LENGTH)
        tls_frame[0] = 0x5A
        tls_frame[1] = 0x5A
        tls_frame[4] = TLS_MIN_FRAME_LENGTH
        assert tls_dev._parse_tls_message(bytes(tls_frame)) == MessageResult.PADDING
        assert tls_dev._bb_fresh_air_pending.state_known is False

        # Stale cloud generation rejected under lock after close_socket().
        gdev = self._make_device("23096633", 1)
        gdev.set_cloud_only(True)
        gdev._is_run = True
        gen_before = gdev._cloud_send_generation
        gdev.close_socket()
        assert (
            gdev._dispatch_decoded_message(
                captured,
                expected_generation=gen_before,
            )
            is False
        )
        assert gdev._bb_fresh_air_pending.state_known is False
        assert gdev._last_cloud_reply == 0.0

    def test_bb_transient_x11_probe_failure_recovers_without_reconnect(self) -> None:
        """Transient X11 failure during probe must not blacklist X11."""
        captured = bytes.fromhex(
            "aa5aac00000000000803bb5000ffff1101800000000057663200000000320001"
            "2800007804523266000400000000000000000000000000000000000000413c64"
            "0000002f000001e00000400003002828003000000000000046b7ef",
        )
        x10_reply = bytes.fromhex(_BB_QUERY_10_REPLY)
        x30_body = bytearray(bytes.fromhex(_BB_QUERY_30_REPLY)[10:-1])
        x30_body[1] = len(x30_body)
        x30_reply = bytes(self._response(x30_body))

        async def run_partial_probe_recovery() -> None:
            cdev = self._make_bb_legacy_device("23096633", 1)
            cdev.set_cloud_only(True)
            cdev._is_run = True
            cdev._appliance_query = False
            cdev._used_subprotocol = True
            x11_attempts = 0
            x11_state = {"online": False}
            sent_subtypes: list[int] = []

            async def send_cloud(data: bytes) -> bytes | None:
                nonlocal x11_attempts
                # Outer frame: header (10B) + AA subprotocol request body.
                subtype = data[15] if len(data) > 15 and data[10] == 0xAA else -1
                sent_subtypes.append(subtype)
                if subtype == 0x10:
                    return x10_reply
                if subtype == 0x30:
                    return x30_reply
                if subtype == 0x11:
                    x11_attempts += 1
                    return captured if x11_state["online"] else None
                return None

            cdev.set_cloud_send_factory(send_cloud)
            with patch("midealan.device.QUERY_TIMEOUT", 0.01):
                await cdev.refresh_status(check_protocol=True)
            assert x11_attempts == 2
            assert "SubProtocolQuery11" not in cdev._unsupported_protocol

            def is_ready() -> bool:
                return cdev._bb_fresh_air_pending.state_known

            assert not is_ready()

            # Restore X11 and verify recovery refresh enables X20 writes.
            x11_state["online"] = True
            await cdev.refresh_status()
            assert is_ready()
            sent_subtypes.clear()
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                cdev.set_attribute(DeviceAttributes.power, False)
                await asyncio.sleep(0)
                cdev.set_attribute(DeviceAttributes.mode, 4)
                await asyncio.sleep(0)
            assert sent_subtypes.count(0x20) == 2

        asyncio.run(run_partial_probe_recovery())

    def test_bb_c002_incremental_routing_and_unknown_x11(self) -> None:
        """Route 23096633 controls via C0/02 even before X11 fresh-air arrives."""
        device = self._make_device("23096633", 1)
        device._writer = Mock()
        assert device._model_capabilities.has_bb_c002_incremental is True
        assert device._bb_fresh_air_pending.state_known is False
        ud_angle = next(iter(device._wind_ud_angles.values()))
        lr_angle = next(iter(device._wind_lr_angles.values()))

        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.power, True)
            device.set_attribute(DeviceAttributes.mode, 4)
            device.set_attribute(DeviceAttributes.mode, 0)
            device.set_target_temperature(21.5, mode=None)
            device.set_target_temperature(22.0, mode=2)
            device.set_attribute(DeviceAttributes.fan_speed, 60)
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            device.set_attribute(DeviceAttributes.aux_heat_mode, "aux_only")
            device.set_attribute(DeviceAttributes.aux_heat_mode, "off")
            device.set_attribute(DeviceAttributes.boost_mode, True)
            device.set_attribute(DeviceAttributes.boost_mode, False)
            device.set_attribute(DeviceAttributes.eco_mode, True)
            device.set_attribute(DeviceAttributes.eco_mode, False)
            device.set_attribute(DeviceAttributes.swing_vertical, True)
            device.set_attribute(DeviceAttributes.swing_horizontal, True)
            device.set_swing(False, True)
            device.set_attribute(DeviceAttributes.wind_ud_angle, ud_angle)
            device.set_attribute(DeviceAttributes.wind_lr_angle, lr_angle)
            device.set_attribute(DeviceAttributes.wind_ud_angle, "InvalidAngle")
            device.set_attribute(DeviceAttributes.wind_lr_angle, "InvalidAngle")

        cmds = [call.args[0] for call in send.call_args_list]
        assert len(cmds) == 18
        assert all(isinstance(cmd, SubProtocolIncrementalSet) for cmd in cmds)
        # power=True, mode=4, mode=0 -> power=False
        assert cmds[0]._subprotocol_body[15:17] == b"\x01\x01"
        assert cmds[1].power is True
        assert cmds[1].mode == 4
        assert cmds[1].dry is False
        assert cmds[2].power is False
        assert cmds[2].mode is None
        # target_temperature=21.5 without mode, then 22.0 with cool mode
        assert cmds[3].power is None
        assert cmds[3]._subprotocol_body[24] == 0xC9
        assert cmds[4].power is True
        assert cmds[4].mode == 2
        assert cmds[4].dry is False
        assert cmds[4]._subprotocol_body[24] == 0xCA
        # Fan speed 60
        assert cmds[5]._subprotocol_body[25] == 0xBC
        # aux_heat_mode: aux_heat, aux_only, off
        assert cmds[6].power is True
        assert cmds[6].mode == 4
        assert cmds[6].aux_heating is True
        assert cmds[7].aux_heating is True
        assert cmds[8].power is None
        assert cmds[8].aux_heating is False
        # boost_mode / eco_mode mutual exclusion (also clears sleep_mode)
        assert cmds[9].boost_mode is True
        assert cmds[9].eco_mode is False
        assert cmds[9].sleep_mode is False
        assert cmds[9]._subprotocol_body[17:19] == b"\x40\x00"
        assert cmds[10].boost_mode is False
        assert cmds[10].eco_mode is None
        assert cmds[10].sleep_mode is None
        assert cmds[11].eco_mode is True
        assert cmds[11].boost_mode is False
        assert cmds[11].sleep_mode is False
        assert cmds[11]._subprotocol_body[17:19] == b"\x40\x00"
        assert cmds[12].eco_mode is False
        assert cmds[12].boost_mode is None
        assert cmds[12].sleep_mode is None
        # swing and fixed direction
        assert cmds[13].swing_vertical is True
        assert cmds[14].swing_horizontal is True
        assert cmds[15].swing_vertical is False
        assert cmds[15].swing_horizontal is True
        assert cmds[16].swing_vertical is False
        assert cmds[16].wind_ud_angle is not None
        assert cmds[17].swing_horizontal is False
        assert cmds[17].wind_lr_angle is not None

        # sleep_mode and direct factory calls still use the 0x20 fallback.
        device._bb_fresh_air_pending.mark_known(device._writer)
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as fallback_send:
            device.set_attribute(DeviceAttributes.sleep_mode, True)
            manual = device.make_subprotocol_message_set()
            manual.target_temperature = 25.0
            device.build_send(manual)
        assert all(
            isinstance(call.args[0], MessageSubProtocolSet)
            for call in fallback_send.call_args_list
        )

    def test_bb_c002_dry_exit_auto_fan_and_aux_supersede(self) -> None:
        """Resolve DRY->HEAT auto fan at dispatch and supersede PTC cleanly."""
        dev = self._make_device("23096633", 1)
        loop_mock = Mock()
        dev._writer = Mock()
        dev._stream_loop = loop_mock
        full = bytearray(75)
        full[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        full[6] = 0x01
        full[11] = 0x01  # DRY
        full[51] = 0x41
        full[52] = 60
        dev.process_message(self._response(full))
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.set_attribute(DeviceAttributes.mode, 4)
            dev.set_attribute(DeviceAttributes.mode, 2)
            for cb, *args in [
                call.args for call in loop_mock.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            first, second = (call.args[0] for call in send.call_args_list)
            assert first.fan_speed == 102
            assert second.fan_speed is None

            # aux_heat_mode via C0/02 then aux_heating=False via single-control
            # clears both trackers when X11 confirms PTC off.
            loop_mock.call_soon_threadsafe.reset_mock()
            dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            dev.set_attribute(DeviceAttributes.aux_heating, False)
            for cb, *args in [
                call.args for call in loop_mock.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)
            full[7] = 0x80  # PTC off
            full[11] = 0x03  # HEAT
            dev.process_message(self._response(full))
            assert dev.attributes[DeviceAttributes.aux_heating] is False
            assert dev.attributes[DeviceAttributes.aux_heat_mode] == "off"
            assert not dev._bb_aux_heating_pending.entries
            assert DeviceAttributes.aux_heating not in dev._pending_mode_state
            assert DeviceAttributes.aux_heat_mode not in dev._pending_mode_state

    def test_bb_c002_power_on_keeps_heat_and_cloud_rollback_restores_limits(
        self,
    ) -> None:
        """Preserve pending HEAT across OFF->ON and restore limits on error."""
        dev = self._make_device("23096633", 1)
        dev.set_cloud_only(True)
        dev._is_run = True
        dev._capabilities = {
            "temperature": {
                "cool": {"min": 17.0, "max": 30.0},
                "heat": {"min": 16.0, "max": 28.0},
            },
        }
        off_cool = bytearray(75)
        off_cool[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        off_cool[6] = 0x00
        off_cool[7] = 0x80
        off_cool[11] = 0x00  # cool
        off_cool[51] = 0x41
        off_cool[52] = 60

        async def run_cloud_cases() -> None:
            dev.process_message(self._response(off_cool))
            assert dev.attributes[DeviceAttributes.min_temperature] == 17.0
            updates: list[dict[str, object]] = []
            dev.register_update(updates.append)

            # 1. Synchronous cloud factory error publishes no false heat state.
            def sync_fail(_data: bytes) -> Coroutine[object, object, bytes | None]:
                raise OSError("sync boom")

            dev.set_cloud_send_factory(sync_fail)
            with (
                patch("midealan.devices.ac.time.monotonic", return_value=100.0),
                pytest.raises(OSError, match="sync boom"),
            ):
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            assert not any(
                u.get("power") is True
                or u.get("mode") == 4
                or u.get("aux_heating") is True
                for u in updates
            )
            assert dev.attributes[DeviceAttributes.power] is False
            assert dev.attributes[DeviceAttributes.mode] == 2
            assert dev.attributes[DeviceAttributes.aux_heating] is False
            assert dev.attributes[DeviceAttributes.min_temperature] == 17.0
            assert not dev._bb_aux_heating_pending.entries
            assert not dev._pending_mode_state

            # 2. Async cloud failure rolls back mode, aux tracker, and limits.
            async def async_fail(_data: bytes) -> bytes | None:
                raise SocketException("async boom")

            dev.set_cloud_send_factory(async_fail)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            assert dev.attributes[DeviceAttributes.power] is False
            assert dev.attributes[DeviceAttributes.mode] == 2
            assert dev.attributes[DeviceAttributes.aux_heating] is False
            assert dev.attributes[DeviceAttributes.aux_heat_mode] == "off"
            assert dev.attributes[DeviceAttributes.min_temperature] == 17.0
            assert updates[-1][DeviceAttributes.min_temperature.value] == 17.0
            assert not dev._bb_aux_heating_pending.entries
            assert not dev._pending_mode_state

            # 3. HEAT -> OFF -> ON survives stale OFF/COOL X11 report.
            async def ok_cloud(_data: bytes) -> bytes | None:
                return None

            dev.set_cloud_send_factory(ok_cloud)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                dev.set_attribute(DeviceAttributes.mode, 4)
                await asyncio.sleep(0)
                dev.set_attribute(DeviceAttributes.power, False)
                await asyncio.sleep(0)
                dev.set_attribute(DeviceAttributes.power, True)
                await asyncio.sleep(0)
                dev.process_message(self._response(off_cool))
            assert dev.attributes[DeviceAttributes.power] is True
            assert dev.attributes[DeviceAttributes.mode] == 4

        asyncio.run(run_cloud_cases())

    def test_bb_c002_review_regressions(self) -> None:
        """Cover mode=0 temp, airflow pending/confirm, prompt_tone, PTC cap."""
        # 1. set_target_temperature(21.5, mode=0) powers off before X11 arrives.
        dev = self._make_device("23096633", 1)
        dev._writer = Mock()
        assert dev._model_capabilities.has_bb_airflow is True
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.set_attribute(DeviceAttributes.prompt_tone, True)
            dev.set_target_temperature(21.5, mode=0)
            dev.set_attribute(DeviceAttributes.prompt_tone, False)
            dev.set_target_temperature(22.0, mode=None)
            dev.set_swing(True, False)
            dev.set_attribute(DeviceAttributes.fan_speed, 60)

        off_temp, on_temp, swing_cmd, fan_cmd = (
            call.args[0] for call in send.call_args_list
        )
        assert off_temp.power is False
        assert off_temp.mode is None
        assert off_temp.dry is None
        assert off_temp._subprotocol_body[15:17] == b"\x01\x00"
        assert off_temp._subprotocol_body[23] == 0x00
        assert off_temp._subprotocol_body[24] == 0xC9
        assert off_temp._subprotocol_body[28:30] == b"\x20\x20"
        assert on_temp._subprotocol_body[28:30] == b"\x20\x00"
        assert swing_cmd._subprotocol_body[28:30] == b"\x20\x00"
        assert fan_cmd._subprotocol_body[28:30] == b"\x20\x00"

        # 2. Airflow intent is preserved into 0x20 fallback and confirmed by X11.
        dev._bb_fresh_air_pending.mark_known(dev._writer)
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as fallback_send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.set_attribute(DeviceAttributes.sleep_mode, True)
        fallback_cmd = fallback_send.call_args.args[0]
        assert isinstance(fallback_cmd, MessageSubProtocolSet)
        assert fallback_cmd.swing_vertical is True
        assert fallback_cmd.swing_horizontal is False

        x11 = bytearray(75)
        x11[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        x11[7] = 0x83
        x11[35] = 0x50
        x11[51] = 0x41
        x11[52] = 60
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as after_x11_send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.process_message(self._response(x11))
            assert dev.attributes[DeviceAttributes.swing_vertical] is True
            assert dev._bb_airflow_raw_angles[DeviceAttributes.wind_lr_angle] == 5
            assert not dev._bb_airflow_pending.entries
            dev.set_attribute(DeviceAttributes.sleep_mode, True)
        after_x11_cmd = after_x11_send.call_args.args[0]
        assert isinstance(after_x11_cmd, MessageSubProtocolSet)
        assert after_x11_cmd.body[35] == 0x50

        # Explicit fixed-angle write remains protected against a stale angle.
        lr_angle = next(iter(dev._wind_lr_angles.values()))
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as explicit_send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            dev.set_attribute(DeviceAttributes.wind_lr_angle, lr_angle)
            dev.process_message(self._response(x11))
            assert DeviceAttributes.swing_horizontal in dev._bb_airflow_pending.entries
            dev.set_attribute(DeviceAttributes.sleep_mode, True)
        explicit_fallback = explicit_send.call_args_list[-1].args[0]
        assert isinstance(explicit_fallback, MessageSubProtocolSet)
        assert explicit_fallback.wind_lr_angle == (
            explicit_send.call_args_list[0].args[0].wind_lr_angle
        )

        # Non-BB C0 report must not clear pending swing-only intent.
        c0_dev = self._make_device("23096633", 1)
        c0_dev._writer = Mock()
        x11_on = bytearray(x11)
        x11_on[7] = 0x8F
        c0_body = bytearray([0xC0]) + bytearray(25)
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as c0_send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            c0_dev.process_message(self._response(x11_on))
            c0_dev.set_swing(True, False)
            c0_dev.process_message(self._response(c0_body))
            c0_dev.set_attribute(DeviceAttributes.sleep_mode, True)
        c0_fallback = c0_send.call_args_list[-1].args[0]
        assert isinstance(c0_fallback, MessageSubProtocolSet)
        assert c0_fallback.body[7] == 0x83

        # Consecutive swing=True -> swing=False must not pin synthetic angle 0.
        seq_dev = self._make_device("23096633", 1)
        seq_dev._writer = Mock()
        seq_dev._bb_fresh_air_pending.mark_known(seq_dev._writer)
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as seq_send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            seq_dev.set_swing(True, True)
            seq_dev.set_swing(True, False)
            seq_dev.process_message(self._response(x11))
            seq_dev.set_attribute(DeviceAttributes.sleep_mode, True)
        seq_fallback = seq_send.call_args_list[-1].args[0]
        assert isinstance(seq_fallback, MessageSubProtocolSet)
        assert seq_fallback.body[35] == 0x50

        # 3. Cloud failure on set_swing rolls back _bb_airflow_pending.
        cdev = self._make_device("23096633", 1)
        cdev.set_cloud_only(True)
        cdev._is_run = True

        async def run_airflow_rollback() -> None:
            async def fail_cloud(_data: bytes) -> bytes | None:
                raise SocketException("swing boom")

            cdev.set_cloud_send_factory(fail_cloud)
            with patch("midealan.devices.ac.time.monotonic", return_value=100.0):
                cdev.set_swing(True, True)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            assert not cdev._bb_airflow_pending.entries

        asyncio.run(run_airflow_rollback())

        # 4. C0/02 without has_bb_ptc_single_control still routes & confirms PTC.
        ptc_dev = self._make_device("23096633", 1)
        ptc_dev._writer = Mock()
        ptc_dev._model_capabilities = replace(
            ptc_dev._model_capabilities,
            has_bb_ptc_single_control=False,
        )
        assert ptc_dev.make_subprotocol_message_set().bb_ptc_single_control is True
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as ptc_send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            ptc_dev.set_attribute(DeviceAttributes.aux_heat_mode, "aux_heat")
            ptc_dev.set_attribute(DeviceAttributes.aux_heating, False)
        assert all(
            isinstance(call.args[0], SubProtocolIncrementalSet)
            for call in ptc_send.call_args_list
        )
        ptc_off = bytearray(75)
        ptc_off[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        ptc_off[7] = 0x80
        ptc_off[51] = 0x41
        ptc_off[52] = 60
        ptc_dev.process_message(self._response(ptc_off))
        assert not ptc_dev._bb_aux_heating_pending.entries
        assert ptc_dev.attributes[DeviceAttributes.aux_heating] is False

    def test_bb_model_layout_registry_invariants(self) -> None:
        """Every BB fresh-air model must declare the matching control layout."""
        for model_key, caps in AC_MODEL_CAPABILITIES.items():
            if caps.has_bb_fresh_air:
                assert caps.bb_control_layout == BBControlLayout.AC_23096633_V1, (
                    model_key
                )
            else:
                assert caps.bb_control_layout == BBControlLayout.LEGACY_37, model_key

    @pytest.mark.parametrize(
        ("model", "subtype"),
        [("23096633", 1), ("22396559", 1), ("22396713", 1)],
    )
    def test_bb_state_preservation_reset_and_writer_isolation(
        self,
        model: str,
        subtype: int,
    ) -> None:
        """Reconnect resets and writer switches isolate pending BB state."""
        device = self._make_device(model, subtype)
        writer_a = Mock()
        writer_b = Mock()
        device._writer = writer_a

        if device._model_capabilities.has_bb_wired_follow_me:
            device._bb_wired_follow_me.record(writer_a, "follow_me", True, 5.0, 100.0)
            assert device._bb_wired_follow_me.get(writer_b, "follow_me", 100.0) is None
        if device._model_capabilities.has_bb_airflow:
            device._bb_airflow_pending.record(
                writer_a,
                DeviceAttributes.swing_vertical,
                (True, 0),
                5.0,
                100.0,
            )
            assert (
                device._bb_airflow_pending.get(
                    writer_b,
                    DeviceAttributes.swing_vertical,
                    100.0,
                )
                is None
            )
        if device._model_capabilities.has_standard_bb_fresh_air:
            device._bb_standard_fresh_air.mark_known(writer_a)
            device._bb_standard_fresh_air.record(
                writer_a,
                "fresh_air",
                (True, 80),
                5.0,
                100.0,
            )
            assert device._bb_standard_fresh_air.is_known(writer_b) is False
            assert (
                device._bb_standard_fresh_air.get(writer_b, "fresh_air", 100.0) is None
            )
            stale = bytearray(30)
            stale[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
            stale[21:23] = bytes((0, 20))
            device._writer = writer_b
            status = device.process_message(self._response(stale))
            assert status[DeviceAttributes.fresh_air_power] is False
            assert not device._bb_standard_fresh_air.entries
            device._writer = writer_a
        if device._model_capabilities.has_bb_fresh_air:
            device._bb_fresh_air_pending.mark_known(writer_a)
            device._bb_fresh_air_pending.record(writer_a, False, (True, 60), 5.0, 100.0)
            assert device._bb_fresh_air_pending.is_known(writer_b) is False
        if device._model_capabilities.has_bb_ptc_single_control:
            device._bb_aux_heating_pending.record(writer_a, "ptc", True, 5.0, 100.0)
            assert device._bb_aux_heating_pending.get(writer_b, "ptc", 100.0) is None

        device._set_pending_mode_state(4)
        device.reset_init_query()
        assert not device._pending_mode_state
        for tracker in (
            device._bb_wired_follow_me,
            device._bb_airflow_pending,
            device._bb_standard_fresh_air,
            device._bb_fresh_air_pending,
            device._bb_aux_heating_pending,
        ):
            assert tracker.writer is None
            assert not tracker.entries
            assert tracker.state_known is False
            assert tracker.state_writer is None

    def test_standard_bb_fresh_air_live_off_loop_and_speed_inheritance(self) -> None:
        """Unknown standard fresh-air rejects safely off-loop and keeps speed."""
        device = self._make_device("22396713", 1)
        writer = Mock()
        loop = Mock()
        device._writer = writer
        device._stream_loop = loop
        device._attributes[DeviceAttributes.power] = False
        device._attributes[DeviceAttributes.mode] = 2

        with (
            patch.object(device, "close_socket") as close,
            pytest.raises(MideaLanError, match="Fresh-air state is unknown"),
        ):
            device.set_attribute(DeviceAttributes.mode, 4)
        close.assert_not_called()
        loop.call_soon_threadsafe.assert_not_called()
        assert device.attributes[DeviceAttributes.power] is False
        assert device.attributes[DeviceAttributes.mode] == 2
        assert not device._pending_mode_state

        # Pending expiring while queued skips without closing the socket or
        # leaking optimistic heating state into the next fresh-air write.
        initial = bytearray(30)
        initial[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
        initial[21:23] = bytes((1, 20))
        with (
            patch.object(device, "close_socket") as close,
            patch.object(device, "queue_refresh") as refresh,
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0) as clock,
        ):
            device._bb_standard_fresh_air.record(
                writer,
                "fresh_air",
                (True, 80),
                5.0,
                100.0,
            )
            device.set_attribute(DeviceAttributes.mode, 4)
            cb, *args = loop.call_soon_threadsafe.call_args.args
            clock.return_value = 106.0
            cb(*args)
            close.assert_not_called()
            refresh.assert_called_once()
            assert not device._pending_mode_state
            assert device.attributes[DeviceAttributes.power] is False
            assert device.attributes[DeviceAttributes.mode] == 2
            device.set_attribute(DeviceAttributes.fresh_air_power, False)
            cb2, *args2 = loop.call_soon_threadsafe.call_args.args
            cb2(*args2)
            assert (send.call_args.args[0].power, send.call_args.args[0].mode) == (
                False,
                2,
            )

        # Ignored initial mismatch report on writer B must not mark writer B
        # ready and expose writer A's stale fresh-air attributes after expiry.
        writer_b = Mock()
        device.process_message(self._response(initial))
        device.close_socket()
        device._writer = writer_b
        device._stream_loop = None
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ),
            patch("midealan.devices.ac.time.monotonic", return_value=200.0) as clock,
        ):
            device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
            mismatch = bytearray(initial)
            mismatch[21:23] = bytes((0, 60))
            status = device.process_message(self._response(mismatch))
            assert DeviceAttributes.fresh_air_power not in status
            assert device._bb_standard_fresh_air.is_known(writer_b) is False
            clock.return_value = 206.0
            with pytest.raises(MideaLanError, match="Fresh-air state is unknown"):
                device.set_target_temperature(23.0, None)
        device._writer = writer
        device._stream_loop = loop

        # Queued high -> power=False -> power=True -> temp keeps speed 80.
        loop.call_soon_threadsafe.reset_mock()
        device.process_message(self._response(initial))
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
        ):
            device.set_attribute(DeviceAttributes.fresh_air_mode, "high")
            device.set_attribute(DeviceAttributes.fresh_air_power, False)
            device.set_attribute(DeviceAttributes.fresh_air_power, True)
            device.set_target_temperature(23.0, None)
            for cb, *args in [
                call.args for call in loop.call_soon_threadsafe.call_args_list
            ]:
                cb(*args)

        assert [
            bytes(call.args[0]._subprotocol_body[15:17]) for call in send.call_args_list
        ] == [bytes((1, 80)), bytes((0, 80)), bytes((1, 80)), bytes((1, 80))]

        # Direct speed=0 / unknown mode also mark inherit_speed.
        assert (
            device.make_standard_bb_fresh_air_set(
                DeviceAttributes.fresh_air_fan_speed,
                0,
            ).standard_fresh_air_inherit_speed
            is True
        )
        assert (
            device.make_standard_bb_fresh_air_set(
                DeviceAttributes.fresh_air_mode,
                "unknown",
            ).standard_fresh_air_inherit_speed
            is True
        )
        # Reconnect resets state_known and keeps writer B untouched.
        device.close_socket()
        assert device._bb_standard_fresh_air.state_known is False
        assert not device._pending_mode_state

    def test_bb_wired_follow_me_failure_and_composition_with_standard_fresh_air(
        self,
    ) -> None:
        """Failed wired Follow Me writes never stick; BB axes compose atomically."""
        device = self._make_device("23096633", 1)
        writer = Mock()
        device._writer = writer
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=ConnectionResetError,
            ),
            pytest.raises(ConnectionResetError),
        ):
            device.set_attribute(DeviceAttributes.follow_me, True)
        assert not device._bb_wired_follow_me.entries

        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ):
            device.set_attribute(DeviceAttributes.follow_me, True)
        assert device._bb_wired_follow_me.entries["follow_me"][0] is True

        # Offline callbacks invoke caller on_sent with the lock released.
        lock_observed: list[bool] = []

        def probe_lock() -> None:
            acquired = [False]

            def probe() -> None:
                got = device._pending_mode_state_lock.acquire(blocking=False)
                acquired[0] = got
                if got:
                    device._pending_mode_state_lock.release()

            t = threading.Thread(target=probe)
            t.start()
            t.join(timeout=2)
            lock_observed.append(acquired[0])

        def invoke_on_sent(
            _device: MideaDevice,
            _cmd: object,
            _query: bool = False,
            on_sent: Callable[[], None] | None = None,
        ) -> None:
            if on_sent is not None:
                on_sent()

        device._writer = None
        with patch.object(
            MideaDevice,
            "build_send",
            autospec=True,
            side_effect=invoke_on_sent,
        ):
            device.build_send(
                SubProtocolWiredFollowMeSet(ProtocolVersion.V1, True),
                on_sent=probe_lock,
            )
        std_dev = self._make_device("22396713", 1)
        std_cmd = std_dev.make_standard_bb_fresh_air_set(
            DeviceAttributes.fresh_air_power,
            True,
        )
        std_lock_observed: list[bool] = []

        def probe_std_lock() -> None:
            acquired = [False]

            def probe() -> None:
                got = std_dev._pending_mode_state_lock.acquire(blocking=False)
                acquired[0] = got
                if got:
                    std_dev._pending_mode_state_lock.release()

            t = threading.Thread(target=probe)
            t.start()
            t.join(timeout=2)
            std_lock_observed.append(acquired[0])

        with patch.object(
            MideaDevice,
            "build_send",
            autospec=True,
            side_effect=invoke_on_sent,
        ):
            std_dev.build_send(std_cmd, on_sent=probe_std_lock)
        assert lock_observed == [True]
        assert std_lock_observed == [True]

        # Synthetic combined BB capability composes all LEGACY_37 axes in one write.
        combined = self._make_device("22396713", 1)
        combined._writer = writer
        combined._model_capabilities = ACModelCapabilities(
            uses_bb_protocol=True,
            has_bb_wired_follow_me=True,
            has_bb_airflow=True,
            has_standard_bb_fresh_air=True,
        )
        combined._bb_wired_follow_me.record(writer, "follow_me", True, 5.0, 100.0)
        combined._bb_airflow_pending.record(
            writer,
            DeviceAttributes.swing_vertical,
            (True, 0),
            5.0,
            100.0,
        )
        combined._bb_standard_fresh_air.mark_known(writer)
        with (
            patch("midealan.devices.ac.time.monotonic", return_value=100.0),
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
        ):
            combined.set_attribute(DeviceAttributes.fresh_air_mode, "high")
        sent = send.call_args.args[0]
        assert isinstance(sent, MessageSubProtocolSet)
        assert sent.body[10] & 0x40
        assert sent.body[7] & 0x03
        assert sent._subprotocol_body[15:17] == bytes((1, 80))
        assert combined._bb_standard_fresh_air.entries["fresh_air"][0] == (True, 80)

        # Unrelated non-BB frame leaves wired Follow Me pending intact.
        non_bb = bytearray(32)
        non_bb[0] = 0xC0
        combined.process_message(self._response(non_bb))
        assert "follow_me" in combined._bb_wired_follow_me.entries
        # Writer mismatch on BB frame leaves wired Follow Me pending intact.
        combined._writer = Mock()
        bb_reply = bytearray(75)
        bb_reply[:6] = bytearray([0xBB, 0, 0, 0, 0, 0x11])
        combined.process_message(self._response(bb_reply))
        assert "follow_me" in combined._bb_wired_follow_me.entries
        # Matching writer BB frame without pending entry is a no-op.
        combined._bb_wired_follow_me.entries.clear()
        combined._bb_wired_follow_me.writer = combined._writer
        combined.process_message(self._response(bb_reply))
        assert not combined._bb_wired_follow_me.entries

    def test_wind_angle_and_rate_select_properties(self) -> None:
        """Test wind angle and rate select option lists."""
        assert self.device.wind_lr_angles == [
            "off",
            "left",
            "left_mid",
            "middle",
            "right_mid",
            "right",
        ]
        assert self.device.wind_ud_angles == [
            "off",
            "up",
            "up_mid",
            "middle",
            "down_mid",
            "down",
        ]
        # No rate_select capability reported yet: no options offered
        assert self.device.rate_selects == []

        # 2-level device (b5_electricity value 1) reports 50/75/100 gears
        self.device._capabilities["rate_select"] = 1
        assert self.device.rate_selects == ["50", "75", "100"]

        # 5-level device (b5_electricity value 2 or 3) reports the full ladder
        self.device._capabilities["rate_select"] = 2
        assert self.device.rate_selects == ["1", "20", "40", "60", "80", "100"]
        self.device._capabilities["rate_select"] = 3
        assert self.device.rate_selects == ["1", "20", "40", "60", "80", "100"]

    def test_supported_aux_heat_modes_gated_on_ptc_capability(self) -> None:
        """aux_heat_mode options depend on the B5 ptc capability flag."""
        # No ptc capability reported yet: only "off" is offered so the consumer
        # can hide the control (len == 1).
        assert self.device.supported_aux_heat_modes == ["off"]

        # Device advertises ptc (0x0219): both aux-heat modes become available.
        self.device._capabilities["ptc"] = 1
        assert self.device.supported_aux_heat_modes == [
            "off",
            "aux_heat",
            "aux_only",
        ]

        # A falsy ptc value is treated as unsupported.
        self.device._capabilities["ptc"] = 0
        assert self.device.supported_aux_heat_modes == ["off"]

    def test_process_message_decodes_rate_select_per_level(self) -> None:
        """Test an incoming rate_select value decodes via the reported gear map.

        Regression for the "stays unknown" symptom: the raw value must be
        mapped through the level-specific gear map instead of a fixed table.
        """
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.fresh_air_power = False
            mock_message.rate_select = 75

            # 2-level device: raw 75 -> gear "75" (the value from issue #980)
            self.device._capabilities["rate_select"] = 1
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.rate_select.value] == "75"

            # 5-level device: 75 is not a valid gear, so it decodes to None
            self.device._capabilities["rate_select"] = 2
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.rate_select.value] is None

            # 5-level device: raw 40 -> gear "40"
            mock_message.rate_select = 40
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.rate_select.value] == "40"

            # No capability reported: no gear map, decodes to None
            self.device._capabilities["rate_select"] = 0
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.rate_select.value] is None

    def test_capabilities_property_updates_from_b5_response(self) -> None:
        """Test B5 capability flags accumulate into the capabilities property."""
        assert self.device.capabilities == {}
        body = bytearray([0xB5, 0x03])
        body += bytearray([0x14, 0x02, 0x01, 7])  # b5_mode
        body += bytearray([0x12, 0x02, 0x01, 1])  # b5_eco
        body += bytearray([0x1E, 0x02, 0x01, 1])  # b5_anion

        self.device.process_message(self._response(body))

        assert self.device.capabilities == {
            "modes": ["heat", "cool", "auto"],
            "eco": True,
            "anion": True,
        }

    def test_b5_response_publishes_capabilities_in_status(self) -> None:
        """Test the merged capabilities dict is pushed through update_all.

        The HA integration reads ``device.capabilities`` on each status update,
        so process_message must surface the decoded dict rather than only
        caching it internally.
        """
        body = bytearray([0xB5, 0x02])
        body += bytearray([0x14, 0x02, 0x01, 7])  # b5_mode
        body += bytearray([0x12, 0x02, 0x01, 1])  # b5_eco

        # process_message's return value is what parse_message forwards verbatim
        # to update_all(), so the dict here is what listeners receive.
        status = self.device.process_message(self._response(body))

        assert "capabilities" in status
        assert "heat" in status["capabilities"]["modes"]
        assert status["capabilities"] == self.device.capabilities
        # It is a copy, not the internal dict, so listeners cannot corrupt it.
        assert status["capabilities"] is not self.device.capabilities

    def test_non_b5_response_omits_capabilities_from_status(self) -> None:
        """Test non-capability responses do not carry a capabilities key."""
        # A plain C0 state body has no capabilities.
        body = bytearray([0xC0]) + bytearray(20)
        status = self.device.process_message(self._response(body))

        assert "capabilities" not in status

    def test_reset_init_query_re_arms_capability_probes(self) -> None:
        """Test close_socket re-arms the B5 probes like the appliance query.

        A reconnected device must re-probe capabilities from scratch instead of
        reusing the previous result.
        """
        basic = bytearray.fromhex(
            "aa3dac00000000000803b50a1202010114020101150201001e020101170201021a"
            "02010110020101250207203c203c203c00240201014800010101199831",
        )
        additional = bytearray.fromhex(
            "aa2fac00000000000803b5081f0201002c020101160201043900010151000101e3"
            "00010113020101cd000103001a6910",
        )
        self.device.process_message(bytes(basic))
        self.device.process_message(bytes(additional))
        # Snapshot into locals: mypy narrows an asserted attribute to a literal
        # and can't see the opaque reset_init_query() below flips it back, so a
        # direct `is True`/`is False` pair would be reported unreachable.
        probed = (
            self.device._capability_query,
            self.device._support_capability,
            self.device._support_capability_addition,
        )
        assert probed == (False, True, True)

        # A socket close re-arms the basic probe (additional stays disarmed until
        # a fresh basic frame advertises it again).
        self.device._capability_query_retry_at = 100.0
        self.device._capability_addition_query_retry_at = 100.0
        self.device.reset_init_query()
        rearmed: tuple[bool, bool, bool, bool, float | None, float | None] = (
            self.device._capability_query,
            self.device._capability_addition_query,
            self.device._support_capability,
            self.device._support_capability_addition,
            self.device._capability_query_retry_at,
            self.device._capability_addition_query_retry_at,
        )
        assert rearmed == (True, False, False, False, None, None)
        assert [type(q) for q in self.device.build_init_query()] == [CapabilitiesQuery]

    def test_capability_query_lifecycle_stops_after_both_frames(self) -> None:
        """Test the two B5 probes run once then stop, merging both frames.

        The basic frame advertises a second frame, which arms the additional
        query; once the additional frame is parsed, both flags are cleared so no
        capability query is ever sent again.
        """
        basic = bytearray.fromhex(
            "aa3dac00000000000803b50a1202010114020101150201001e020101170201021a"
            "02010110020101250207203c203c203c00240201014800010101199831",
        )
        additional = bytearray.fromhex(
            "aa2fac00000000000803b5081f0201002c020101160201043900010151000101e3"
            "00010113020101cd000103001a6910",
        )

        # Initial state: only the basic probe is armed. Snapshot into a local so
        # mypy's warn_unreachable does not treat the later contradicting asserts
        # (after the opaque process_message calls) as unreachable.
        initial = (
            self.device._capability_query,
            self.device._capability_addition_query,
            self.device._support_capability,
            self.device._support_capability_addition,
        )
        assert initial == (True, False, False, False)
        assert [type(q) for q in self.device.build_init_query()] == [CapabilitiesQuery]

        # Basic frame: records support, clears the basic probe, arms additional.
        self.device._capability_query_retry_at = 100.0
        self.device.process_message(bytes(basic))
        after_basic: tuple[bool, bool, bool, float | None] = (
            self.device._support_capability,
            self.device._capability_query,
            self.device._capability_addition_query,
            self.device._capability_query_retry_at,
        )
        assert after_basic == (True, False, True, None)
        assert [type(q) for q in self.device.build_init_query()] == [
            CapabilitiesAdditionalQuery,
        ]

        # Additional frame: records support and clears the additional probe.
        self.device._capability_addition_query_retry_at = 100.0
        self.device.process_message(bytes(additional))
        after_additional: tuple[bool, bool, float | None] = (
            self.device._support_capability_addition,
            self.device._capability_addition_query,
            self.device._capability_addition_query_retry_at,
        )
        assert after_additional == (True, False, None)
        assert self.device.build_init_query() == []

        # Both frames merged into a single capability dict. rate_select carries
        # the raw B5 b5_electricity level count (4 in this frame), not a bool.
        assert self.device.capabilities["rate_select"] == 4
        modes = self.device.capabilities["modes"]
        assert isinstance(modes, list)
        assert "cool" in modes

    def test_process_message(self) -> None:
        """Test process message."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.prompt_tone = False
            mock_message.power = True
            mock_message.mode = 1
            mock_message.target_temperature = 25.0
            mock_message.fan_speed = 102
            mock_message.swing_vertical = True
            mock_message.swing_horizontal = True
            mock_message.smart_eye = True
            mock_message.dry = True
            mock_message.aux_heating = True
            mock_message.boost_mode = True
            mock_message.power_saving = True
            mock_message.sleep_mode = True
            mock_message.frost_protect = True
            mock_message.comfort_mode = True
            mock_message.eco_mode = True
            mock_message.natural_wind = True
            mock_message.temp_fahrenheit = True
            mock_message.screen_display = True
            mock_message.screen_display_alternate = True
            mock_message.full_dust = True
            mock_message.indoor_temperature = None
            mock_message.outdoor_temperature = None
            mock_message.indoor_humidity = None
            mock_message.breezeless = True
            mock_message.total_energy_consumption = None
            mock_message.current_energy_consumption = None
            mock_message.realtime_power = None
            mock_message.fresh_air_power = True
            mock_message.fresh_air_fan_speed = 0
            mock_message.fresh_air_1 = 1
            mock_message.fresh_air_2 = 1
            mock_message.out_silent = True

            result = self.device.process_message(b"")
            assert result[DeviceAttributes.power.value]
            assert not result[DeviceAttributes.prompt_tone.value]
            assert result[DeviceAttributes.mode.value] == 1
            assert result[DeviceAttributes.target_temperature.value] == 25.0
            assert result[DeviceAttributes.fan_speed.value] == 102
            assert result[DeviceAttributes.swing_vertical.value]
            assert result[DeviceAttributes.swing_horizontal.value]
            assert result[DeviceAttributes.smart_eye.value]
            assert result[DeviceAttributes.dry.value]
            assert result[DeviceAttributes.aux_heating.value]
            assert result[DeviceAttributes.boost_mode.value]
            assert result[DeviceAttributes.power_saving.value]
            assert result[DeviceAttributes.sleep_mode.value]
            assert result[DeviceAttributes.frost_protect.value]
            assert result[DeviceAttributes.comfort_mode.value]
            assert result[DeviceAttributes.eco_mode.value]
            assert result[DeviceAttributes.natural_wind.value]
            assert result[DeviceAttributes.temp_fahrenheit.value]
            assert result[DeviceAttributes.screen_display.value]
            assert result[DeviceAttributes.screen_display_alternate.value]
            assert result[DeviceAttributes.full_dust.value]
            assert result[DeviceAttributes.indoor_temperature.value] is None
            assert result[DeviceAttributes.outdoor_temperature.value] is None
            assert result[DeviceAttributes.indoor_humidity.value] is None
            assert result[DeviceAttributes.breezeless.value]
            assert result[DeviceAttributes.total_energy_consumption.value] is None
            assert result[DeviceAttributes.current_energy_consumption.value] is None
            assert result[DeviceAttributes.realtime_power.value] is None
            assert result[DeviceAttributes.fresh_air_power.value]
            assert result[DeviceAttributes.fresh_air_mode.value] == "off"
            assert result[DeviceAttributes.fresh_air_1.value] == 1
            assert result[DeviceAttributes.fresh_air_2.value] == 1
            assert result[DeviceAttributes.out_silent.value]

            mock_message.fresh_air_fan_speed = 55
            mock_message.fresh_air_1 = None
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.fresh_air_mode.value] == "low"

            mock_message.fresh_air_fan_speed = 100
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.fresh_air_mode.value] == "full"

            mock_message.fresh_air_power = False
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.fresh_air_mode.value] == "off"

            mock_message.power = False
            result = self.device.process_message(b"")
            assert not result[DeviceAttributes.screen_display.value]
            assert not self.device.attributes[DeviceAttributes.screen_display]

    def test_process_message_group_data(self) -> None:
        """Test that group 1/2/7 data is stored in the device attributes."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.power = True
            mock_message.fresh_air_power = False
            mock_message.fresh_air_fan_speed = 0
            mock_message.fresh_air_1 = None
            mock_message.fresh_air_2 = None
            mock_message.swing_vertical = False
            # group 1
            mock_message.compressor_frequency = 28
            mock_message.target_compressor_frequency = 25
            mock_message.compressor_current = 1
            mock_message.compressor_voltage = 232
            mock_message.indoor_ambient_temperature = 20.5
            mock_message.indoor_coil_temperature = 4.0
            mock_message.outdoor_coil_temperature = 26.0
            mock_message.outdoor_ambient_temperature = 19.0
            mock_message.discharge_pipe_temperature = 36
            # group 2
            mock_message.indoor_fan_speed = 424
            mock_message.target_indoor_fan_speed = 416
            mock_message.water_pump_running = False
            mock_message.outdoor_fan_actual_speed = 792
            # group 5
            mock_message.defrosting = True
            # group 7
            mock_message.compressor_power = 269

            result = self.device.process_message(b"")

            assert result[DeviceAttributes.compressor_frequency.value] == 28
            assert result[DeviceAttributes.target_compressor_frequency.value] == 25
            assert result[DeviceAttributes.compressor_current.value] == 1
            assert result[DeviceAttributes.compressor_voltage.value] == 232
            assert result[DeviceAttributes.indoor_ambient_temperature.value] == 20.5
            assert result[DeviceAttributes.indoor_coil_temperature.value] == 4.0
            assert result[DeviceAttributes.outdoor_coil_temperature.value] == 26.0
            assert result[DeviceAttributes.outdoor_ambient_temperature.value] == 19.0
            assert result[DeviceAttributes.discharge_pipe_temperature.value] == 36
            assert result[DeviceAttributes.indoor_fan_speed.value] == 424
            assert result[DeviceAttributes.target_indoor_fan_speed.value] == 416
            assert result[DeviceAttributes.water_pump_running.value] is False
            assert result[DeviceAttributes.outdoor_fan_actual_speed.value] == 792
            assert result[DeviceAttributes.defrosting.value] is True
            assert result[DeviceAttributes.compressor_power.value] == 269

    def test_set_attribute_group_data_is_read_only(self) -> None:
        """Test that group data attributes never send a set message."""
        with patch.object(self.device, "build_send") as mock_build_send:
            for attr in [
                DeviceAttributes.compressor_frequency,
                DeviceAttributes.target_compressor_frequency,
                DeviceAttributes.compressor_current,
                DeviceAttributes.compressor_voltage,
                DeviceAttributes.indoor_ambient_temperature,
                DeviceAttributes.indoor_coil_temperature,
                DeviceAttributes.outdoor_coil_temperature,
                DeviceAttributes.outdoor_ambient_temperature,
                DeviceAttributes.discharge_pipe_temperature,
                DeviceAttributes.indoor_fan_speed,
                DeviceAttributes.target_indoor_fan_speed,
                DeviceAttributes.water_pump_running,
                DeviceAttributes.defrosting,
                DeviceAttributes.defrost_phase,
                DeviceAttributes.compressor_cumulative_hours,
                DeviceAttributes.outdoor_fan_target_speed,
                DeviceAttributes.compressor_current_runtime,
                DeviceAttributes.outdoor_fan_actual_speed,
                DeviceAttributes.compressor_power,
            ]:
                assert attr in self.device.attributes
                self.device.set_attribute(attr.value, 1)
            mock_build_send.assert_not_called()

    def test_c1_group5_diagnostics_invalid_values_clear_device_state(self) -> None:
        """A short reply preserves diagnostics, explicit unknowns clear them."""
        frame = bytearray.fromhex(
            "aa20ac00000000000203c1210145004aae356400000000501a1200cc9c0001820f",
        )
        device = self._make_device("unknown", 1)
        device.process_message(bytes(frame))

        short = frame[:21]
        short.append(calculate(short[10:]))
        short[1] = len(short)
        short.append(MessageBase.checksum(short[1:]))
        reported = device.process_message(bytes(short))
        assert DeviceAttributes.defrost_phase not in reported
        assert DeviceAttributes.compressor_cumulative_hours not in reported
        assert DeviceAttributes.outdoor_fan_target_speed not in reported
        assert DeviceAttributes.compressor_current_runtime not in reported
        assert device.attributes[DeviceAttributes.compressor_current_runtime] == 5120
        assert device.attributes[DeviceAttributes.outdoor_fan_target_speed] == 800
        assert device.attributes[DeviceAttributes.defrost_phase] == "inactive"
        assert device.attributes[DeviceAttributes.compressor_cumulative_hours] == 4634

        frame[18] = 0xFF  # All fan bytes are numeric until a sentinel is documented.
        frame[20] = 0xFF
        frame[24:26] = bytes.fromhex("ffff")
        frame[-2] = calculate(frame[10:-2])
        frame[-1] = MessageBase.checksum(frame[1:-1])
        reported = device.process_message(bytes(frame))
        assert reported[DeviceAttributes.defrosting] is True
        assert reported[DeviceAttributes.outdoor_fan_target_speed] == 2040
        assert reported[DeviceAttributes.defrost_phase] is None
        assert reported[DeviceAttributes.compressor_cumulative_hours] is None
        assert device.attributes[DeviceAttributes.defrost_phase] is None
        assert device.attributes[DeviceAttributes.compressor_cumulative_hours] is None

    def test_c1_group5_current_runtime_wraps(self) -> None:
        """Report each step across the device counter wrap."""
        frame = bytearray.fromhex(
            "aa20ac00000000000203c1210145004aae356400000000501a1200cc9c0001820f",
        )
        device = self._make_device("00000Q11", 0)
        attr = DeviceAttributes.compressor_current_runtime
        for raw, seconds in ((0xFE, 16256), (0xFF, 16320), (0x00, 0), (0x01, 64)):
            frame[23] = raw
            frame[-2] = calculate(frame[10:-2])
            frame[-1] = MessageBase.checksum(frame[1:-1])
            report = device.process_message(bytes(frame))

            assert report[attr] == seconds
            assert device.attributes[attr] == seconds

    @pytest.mark.parametrize(
        ("raw_phase", "expected_phase"),
        [(0, "inactive"), (1, "starting"), (2, "active"), (3, "ending")],
    )
    def test_c1_group5_defrost_phase_uses_semantic_state(
        self,
        raw_phase: int,
        expected_phase: str,
    ) -> None:
        """Translate the Lua defrostingStep register at the device boundary."""
        frame = bytearray.fromhex(
            "aa20ac00000000000203c1210145004aae356400000000501a1200cc9c0001820f",
        )
        frame[20] = raw_phase
        frame[-2] = calculate(frame[10:-2])
        frame[-1] = MessageBase.checksum(frame[1:-1])
        device = self._make_device("unknown", 1)

        report = device.process_message(bytes(frame))

        assert report[DeviceAttributes.defrost_phase] == expected_phase
        assert device.attributes[DeviceAttributes.defrost_phase] == expected_phase

    @staticmethod
    def _c0_with_timers(on_slot: int, off_slot: int, minutes: int) -> bytearray:
        body = bytearray(24)
        body[0] = 0xC0
        body[1] = 0x01  # power on
        body[4], body[5], body[6] = on_slot, off_slot, minutes
        return body

    def test_c0_timers_update_attributes(self) -> None:
        """Test C0 status timer bytes update the timer attributes."""
        status = self.device.process_message(
            self._response(self._c0_with_timers(0x7F, 0x88, 0xFF)),
        )
        assert status[DeviceAttributes.power_off_timer.value] == 120
        assert status[DeviceAttributes.power_on_timer.value] == 0

    def test_set_attribute_timer_uses_state_set(self) -> None:
        """Test a timer set on a fixed-header device sends a StateSet."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power_off_timer.value, 120)
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, StateSet)
            assert message.power_off_timer == 120
            assert message.power_on_timer == 0

    def test_set_attribute_timer_keeps_other_slot(self) -> None:
        """Test setting one slot re-sends the other armed slot."""
        self.device.process_message(
            self._response(self._c0_with_timers(0x96, 0x7F, 0xFF)),
        )
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power_off_timer.value, 0)
            message = mock_build_send.call_args[0][0]
            assert message.power_on_timer == 330
            assert message.power_off_timer == 0

    def test_state_set_carries_armed_timers(self) -> None:
        """Test routine StateSets keep an armed timer instead of clearing it."""
        assert self.device.make_message_set().power_off_timer is None
        self.device.process_message(
            self._response(self._c0_with_timers(0x7F, 0x88, 0xFF)),
        )
        message = self.device.make_message_set()
        assert message.power_off_timer == 120
        assert message.power_on_timer == 0

    def test_target_temperature_set_preserves_follow_me(self) -> None:
        """A full-state target write must echo the remote's active Follow Me bit."""
        c0_body = bytearray.fromhex(
            "c00185507f7f00308000005e3000000000000000000000c3",
        )
        self.device.process_message(self._response(c0_body))

        with patch.object(self.device, "build_send") as send:
            self.device.set_target_temperature(20, mode=None)

        message = send.call_args.args[0]
        assert isinstance(message, StateSet)
        assert message.follow_me is True
        assert message.body[8] & 0x80

    def test_explicit_follow_me_write_updates_full_state_cache(self) -> None:
        """A successful explicit Follow Me write survives the next full set."""
        with patch.object(self.device, "build_send"):
            self.device.set_attribute(DeviceAttributes.follow_me, True)

        assert self.device.attributes[DeviceAttributes.follow_me] is True
        assert self.device.make_message_set().follow_me is True

    def test_power_set_clears_timers(self) -> None:
        """Test a power command clears armed timers, like the vendor app."""
        self.device.process_message(
            self._response(self._c0_with_timers(0x7F, 0x88, 0xFF)),
        )
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power.value, False)
            message = mock_build_send.call_args[0][0]
            assert message.power_off_timer is None
            assert message.body[4:7] == bytearray([0x00, 0x00, 0x00])
        # The cache is cleared too, so the next StateSet doesn't re-arm.
        assert self.device.attributes[DeviceAttributes.power_off_timer] == 0
        assert self.device.make_message_set().power_off_timer is None

    def test_power_set_without_change_keeps_timers(self) -> None:
        """Test a turn-on of a running unit doesn't disarm its off-timer."""
        self.device.process_message(
            self._response(self._c0_with_timers(0x7F, 0x88, 0xFF)),
        )
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power.value, True)
            message = mock_build_send.call_args[0][0]
            assert message.power_off_timer == 120
        assert self.device.attributes[DeviceAttributes.power_off_timer] == 120

    def test_state_set_carries_new_protocol_timers(self) -> None:
        """Test a 0x7e-reported timer is carried in the fixed-header bytes."""
        self.device._timers_in_new_protocol = True
        self.device._attributes[DeviceAttributes.power_off_timer] = 5
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_target_temperature(23.0, None)
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, StateSet)
            # 5 min: armed slot 0x80, power-off nibble 15 - 5 = 0x0A.
            assert message.body[4:7] == bytearray([0x7F, 0x80, 0xFA])

    def test_set_attribute_timer_uses_properties_set(self) -> None:
        """Test timers reported in the 0x7e payload are set via PropertiesSet."""
        self.device._timers_in_new_protocol = True
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power_on_timer.value, 30)
            message = mock_build_send.call_args[0][0]
            assert isinstance(message, PropertiesSet)
            assert message.power_on_timer == 30
            assert message.power_off_timer is None

    def test_c0_timers_ignored_after_new_protocol_timers(self) -> None:
        """Test the 0x7e payload stays the timer source once it was seen."""
        self.device._timers_in_new_protocol = True
        self.device._attributes[DeviceAttributes.power_off_timer] = 60
        status = self.device.process_message(
            self._response(self._c0_with_timers(0x7F, 0x7F, 0xFF)),
        )
        assert DeviceAttributes.power_off_timer.value not in status
        assert self.device.attributes[DeviceAttributes.power_off_timer] == 60

    def test_set_attribute_timer_unsupported_on_subprotocol(self) -> None:
        """Test the BB subprotocol path sends nothing for timers."""
        self.device._used_subprotocol = True
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power_off_timer.value, 120)
            mock_build_send.assert_not_called()
        assert self.device.attributes[DeviceAttributes.power_off_timer] is None

    @pytest.mark.parametrize("new_protocol", [False, True])
    def test_set_attribute_timer_updates_cache(self, new_protocol: bool) -> None:
        """Test a timer set updates the cached value before the next reply."""
        self.device._timers_in_new_protocol = new_protocol
        with (
            patch.object(self.device, "build_send"),
            patch.object(self.device, "update_all") as mock_update_all,
        ):
            self.device.set_attribute(DeviceAttributes.power_off_timer.value, 5)
            mock_update_all.assert_called_once_with(
                {DeviceAttributes.power_off_timer.value: 5},
            )
        assert self.device.attributes[DeviceAttributes.power_off_timer] == 5

    def test_set_attribute_timer_ignores_bool(self) -> None:
        """Test a boolean is not taken as a 1-minute timer."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power_off_timer.value, True)
            mock_build_send.assert_not_called()

    def test_set_target_temperature(self) -> None:
        """Test set target temperature."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_target_temperature(22.5, 1)
            mock_build_send.assert_called_once()
            message = mock_build_send.call_args[0][0]
            assert message.target_temperature == 22.5
            assert message.mode == 1
            assert message.power
            self.device._used_subprotocol = True
            self.device.set_target_temperature(22.5, 1)

    def test_process_message_ignores_stale_c0_temperatures_after_new_protocol(
        self,
    ) -> None:
        """After 0x7e temperatures are seen, stale C0 temperatures are ignored."""
        new_protocol_msg = SimpleNamespace(
            body_type=ListTypes.B5,
            has_new_protocol_temperature=True,
            power=True,
            target_temperature=27.0,
            indoor_temperature=28.8,
            outdoor_temperature=None,
        )
        stale_c0_msg = SimpleNamespace(
            body_type=ListTypes.C0,
            power=True,
            target_temperature=16.0,
            indoor_temperature=4.2,
            outdoor_temperature=None,
        )

        with patch(
            "midealan.devices.ac.MessageACResponse",
            side_effect=[new_protocol_msg, stale_c0_msg],
        ):
            first = self.device.process_message(b"")
            assert first[DeviceAttributes.target_temperature.value] == 27.0
            assert first[DeviceAttributes.indoor_temperature.value] == 28.8

            second = self.device.process_message(b"")
            assert DeviceAttributes.target_temperature.value not in second
            assert DeviceAttributes.indoor_temperature.value not in second
            assert self.device.attributes[DeviceAttributes.target_temperature] == 27.0
            assert self.device.attributes[DeviceAttributes.indoor_temperature] == 28.8

    @pytest.mark.parametrize("model", ["00000Q1B", "00000Q1F"])
    def test_process_message_ignores_stale_a0_screen_display(
        self,
        model: str,
    ) -> None:
        """Keep C0 display state while accepting other A0 attributes."""
        device = self._make_device(model, 44204)
        c0_off_message = SimpleNamespace(
            body_type=ListTypes.C0,
            power=True,
            screen_display=False,
        )
        stale_a0_message = SimpleNamespace(
            body_type=ListTypes.A0,
            power=True,
            target_temperature=25.0,
            screen_display=True,
        )
        b1_message = SimpleNamespace(
            body_type=ListTypes.B1,
            screen_display_alternate=True,
        )
        c0_on_message = SimpleNamespace(
            body_type=ListTypes.C0,
            power=True,
            screen_display=True,
        )

        with patch(
            "midealan.devices.ac.MessageACResponse",
            side_effect=[
                c0_off_message,
                stale_a0_message,
                b1_message,
            ],
        ):
            c0_off = device.process_message(b"")
            stale_a0 = device.process_message(b"")
            b1 = device.process_message(b"")

        assert c0_off[DeviceAttributes.screen_display.value] is False
        assert DeviceAttributes.screen_display.value not in stale_a0
        assert stale_a0[DeviceAttributes.target_temperature.value] == 25.0
        assert b1[DeviceAttributes.screen_display_alternate.value]
        with patch.object(device, "build_send") as mock_build_send:
            device.set_attribute(DeviceAttributes.screen_display.value, True)
            mock_build_send.assert_called_once()
            assert isinstance(mock_build_send.call_args[0][0], ToggleDisplay)

        with patch(
            "midealan.devices.ac.MessageACResponse",
            return_value=c0_on_message,
        ):
            c0_on = device.process_message(b"")

        assert c0_on[DeviceAttributes.screen_display.value]
        assert device.attributes[DeviceAttributes.screen_display]
        with patch.object(device, "build_send") as mock_build_send:
            device.set_attribute(DeviceAttributes.screen_display.value, True)
            mock_build_send.assert_not_called()

    @pytest.mark.parametrize(
        ("model", "subtype"),
        [("other_model", 44204), ("00000Q1B", 1), ("00000Q1F", 1)],
    )
    def test_process_message_accepts_a0_display_for_other_models(
        self,
        model: str,
        subtype: int,
    ) -> None:
        """Keep A0 display updates enabled outside exact affected keys."""
        device = self._make_device(model, subtype)
        a0_message = SimpleNamespace(
            body_type=ListTypes.A0,
            power=True,
            screen_display=True,
        )

        with patch(
            "midealan.devices.ac.MessageACResponse",
            return_value=a0_message,
        ):
            status = device.process_message(b"")

        assert status[DeviceAttributes.screen_display.value]
        assert device.attributes[DeviceAttributes.screen_display]

    @pytest.mark.parametrize(
        ("model", "sn8"),
        [
            ("22019053", None),
            ("marketing-name", "22019053"),
            ("22390001", None),
            ("marketing-name", "22390001"),
            ("22390003", None),
            ("marketing-name", "22390003"),
        ],
    )
    def test_process_message_uses_lua_a0_byte11_display_layout(
        self,
        model: str,
        sn8: str | None,
    ) -> None:
        """Newer Lua families read A0 display state from byte 11 low bits."""
        device = self._make_device(model, 1)
        device._sn8 = sn8
        off_body = bytearray(18)
        off_body[11] = 0x07
        on_body = bytearray(18)
        on_body[14] = 0x70
        off_message = SimpleNamespace(
            body_type=ListTypes.A0,
            body=off_body,
            power=True,
            screen_display=True,
        )
        on_message = SimpleNamespace(
            body_type=ListTypes.A0,
            body=on_body,
            power=True,
            screen_display=False,
        )

        with patch(
            "midealan.devices.ac.MessageACResponse",
            side_effect=[off_message, on_message],
        ):
            off_status = device.process_message(b"")
            on_status = device.process_message(b"")

        assert off_status[DeviceAttributes.screen_display.value] is False
        assert on_status[DeviceAttributes.screen_display.value] is True

    def test_process_message_ignores_incomplete_lua_a0_display_body(self) -> None:
        """Do not publish display state when the A0 body was not decoded."""
        device = self._make_device("22390001", 1)
        device._attributes[DeviceAttributes.power] = True
        device._attributes[DeviceAttributes.screen_display] = True
        incomplete_message = SimpleNamespace(
            body_type=ListTypes.A0,
            body=bytearray(12),
        )

        with patch(
            "midealan.devices.ac.MessageACResponse",
            return_value=incomplete_message,
        ):
            status = device.process_message(b"")

        assert DeviceAttributes.screen_display.value not in status
        assert device.attributes[DeviceAttributes.screen_display] is True

    @staticmethod
    def _new_protocol_temperature_response() -> bytes:
        """Build a B1 query frame carrying a valid 0x7e temperature payload."""
        body = bytearray(62)
        body[0] = 0xB1
        body[1] = 0x01  # one property
        body[2] = 0x7E  # tag 0x7e, low byte
        body[3] = 0x00  # tag 0x7e, high byte
        body[4] = 0x00  # fixed byte of the 5-byte pack
        body[5] = 0x38  # payload length: 56
        payload = bytearray(56)
        payload[1] = 0x1D  # 26.0 C setpoint
        payload[40] = 0x6A  # 28.8 C indoor temperature
        payload[41] = 0x08
        body[6 : 6 + len(payload)] = payload
        header = bytearray([0xAA, 0, 0xAC, 0, 0, 0, 0, 0, 1, 3])
        header[1] = len(header) + len(body)
        frame = header + body
        frame.append(MessageBase.checksum(frame[1:]))
        return bytes(frame)

    def test_sn8_temperature_layout_preserves_display(self) -> None:
        """For 22013279, 0x7e byte 1 bit 0 belongs to the setpoint."""
        device = self._make_device("marketing-name", 8, sn8="22013279")
        device._attributes[DeviceAttributes.power] = True
        device._attributes[DeviceAttributes.screen_display] = False

        status = device.process_message(self._new_protocol_temperature_response())

        assert DeviceAttributes.screen_display.value not in status
        assert device.attributes[DeviceAttributes.screen_display] is False
        assert device._prefer_new_protocol_temperature
        with patch.object(device, "build_send") as send:
            device.set_attribute(DeviceAttributes.screen_display.value, True)
            send.assert_called_once()
            assert isinstance(send.call_args.args[0], ToggleDisplay)

    def test_process_message_0x7e_temperatures_are_gated_by_model(self) -> None:
        """22013279 latches 0x7e temperatures; other models read dual-path."""
        frame = self._new_protocol_temperature_response()

        # The gate is deliberately model-only, including subtype 1 which was
        # not among the prior subtype allowlist values.
        for subtype in (0, 1, 8):
            device = self._make_device("22013279", subtype)
            status = device.process_message(frame)
            assert status[DeviceAttributes.target_temperature.value] == 26.0
            assert status[DeviceAttributes.indoor_temperature.value] == 28.8
            assert device._prefer_new_protocol_temperature

        # The known 22251759 / 32773 device reads the 0x7e temperatures
        # dual-path: they are exposed as an additional update source, but no
        # latch is set, so its C0 temperatures (including the outdoor reading
        # not available from the 0x7e response) keep updating as well.
        other = self._make_device("22251759", 32773)
        status = other.process_message(frame)
        assert status[DeviceAttributes.target_temperature.value] == 26.0
        assert status[DeviceAttributes.indoor_temperature.value] == 28.8
        assert not other._prefer_new_protocol_temperature

        # A later C0 response still updates the C0-sourced temperatures -
        # including the outdoor reading the 0x7e payload never carries -
        # because reading 0x7e temperatures on this model does not latch.
        status = other.process_message(
            self._response(bytearray(MODEL_220F4047_C0_BODY)),
        )
        assert status[DeviceAttributes.target_temperature.value] == 16.5
        assert status[DeviceAttributes.indoor_temperature.value] == -2.3
        assert status[DeviceAttributes.outdoor_temperature.value] == -9.0
        assert not other._prefer_new_protocol_temperature

    def test_power_saving_control(self) -> None:
        """Test power saving control and preset exclusivity."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power_saving, True)
            message = mock_build_send.call_args[0][0]
            assert message.power_saving
            assert not message.boost_mode
            assert not message.sleep_mode
            assert not message.eco_mode
            assert not message.comfort_mode
            assert not message.frost_protect

            self.device._attributes[DeviceAttributes.power_saving] = True
            self.device.set_target_temperature(22.5, None)
            message = mock_build_send.call_args[0][0]
            assert message.power_saving

            self.device.set_attribute(DeviceAttributes.boost_mode, True)
            message = mock_build_send.call_args[0][0]
            assert message.boost_mode
            assert not message.power_saving

    def test_power_saving_unsupported_for_subprotocol(self) -> None:
        """Test power saving is not sent with the unsupported subprotocol."""
        self.device._used_subprotocol = True
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.power_saving, True)
            mock_build_send.assert_not_called()

    def test_set_swing(self) -> None:
        """Test set swing."""
        with patch.object(self.device, "send_message_v2") as mock_build_send:
            self.device.set_swing(True, False)
            mock_build_send.assert_called()

    def test_set_swing_subprotocol(self) -> None:
        """Test set swing with subprotocol device."""
        self.device._used_subprotocol = True
        with patch.object(self.device, "send_message_v2") as mock_build_send:
            self.device.set_swing(True, False)
            mock_build_send.assert_called()

    @pytest.mark.parametrize("model", ["22396559", "22396563", "22396569"])
    @pytest.mark.parametrize("data_type", [0x11, 0x20, 0xF1])
    def test_central_airflow_status(self, model: str, data_type: int) -> None:
        """Decode the model's BB swing and fixed directions."""
        body = bytearray([0xBB, 0x50, 0, 0xFF, 0xFF, data_type]) + bytearray(74)
        body[7] = 0x81
        body[35] = 0x73
        frame = self._response(body)
        device = self._make_device(model, 1)
        assert any(
            isinstance(query, SubProtocolQuery11) for query in device.build_query()
        )
        status = device.process_message(frame)
        assert status["swing_vertical"] is True
        assert status["swing_horizontal"] is False
        assert status["wind_ud_angle"] == "up_mid"
        assert status["wind_lr_angle"] == "right_mid"
        assert "swing_vertical" not in self._make_device(model, 2).process_message(
            frame,
        )
        assert "swing_vertical" not in device.process_message(
            self._response(body[:36]),
        )
        assert "swing_vertical" not in device.process_message(
            self._response(bytearray([0xC0]) + bytearray(25)),
        )

    @pytest.mark.parametrize("model", ["22396559", "22396563", "22396569"])
    @pytest.mark.parametrize(
        ("vertical", "horizontal", "mask", "direction"),
        [
            (False, False, 0x00, 0x91),
            (True, False, 0x03, 0x90),
            (False, True, 0x0C, 0x01),
            (True, True, 0x0F, 0x00),
        ],
    )
    def test_central_airflow_swing(
        self,
        model: str,
        vertical: bool,
        horizontal: bool,
        mask: int,
        direction: int,
    ) -> None:
        """Use BB SET for each climate swing setting."""
        device = self._make_device(model, 1)
        body = bytearray([0xBB, 0x50, 0, 0xFF, 0xFF, 0x11]) + bytearray(74)
        body[35] = 0x91
        device.process_message(self._response(body))
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.set_swing(vertical, horizontal)
            frame = send.call_args.args[0].body
            assert frame[5] == 0x20
            assert frame[7] & 0x0F == mask
            assert frame[35] == direction

    def test_central_airflow_follow_up_writes(self) -> None:
        """Carry unconfirmed axes across angle, swing and temperature writes."""
        device = self._make_device("22396569", 1)
        device._writer = Mock()
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.set_attribute(DeviceAttributes.swing_vertical, True)
            device.set_attribute(DeviceAttributes.swing_horizontal, True)
            assert send.call_args.args[0].body[7] & 0x0F == 0x0F
            assert device.get_attribute(DeviceAttributes.swing_vertical) is False

            device.set_attribute(DeviceAttributes.wind_ud_angle, "middle")
            frame = send.call_args.args[0].body
            assert frame[7] & 0x0F == 0x0C
            assert frame[35] == 0x05

            device.set_attribute(DeviceAttributes.wind_lr_angle, "left_mid")
            device.set_target_temperature(22.5, None)
            frame = send.call_args.args[0].body
            assert frame[7] & 0x0F == 0x00
            assert frame[35] == 0x35

            send.reset_mock()
            device.set_attribute(DeviceAttributes.wind_lr_angle, "auto")
            send.assert_not_called()

    def test_central_airflow_confirmation_timeout_and_failure(self) -> None:
        """Retire confirmed or expired writes and keep intent when sending fails."""
        device = self._make_device("22396569", 1)
        device._writer = Mock()
        body = bytearray([0xBB, 0x50, 0, 0xFF, 0xFF, 0x11]) + bytearray(74)
        vertical = DeviceAttributes.swing_vertical
        horizontal = DeviceAttributes.swing_horizontal
        with (
            patch.object(
                MideaDevice,
                "_build_send",
                side_effect=self._confirm_central_airflow_send,
            ) as send,
            patch("midealan.devices.ac.time.monotonic", return_value=100) as clock,
        ):
            device.set_swing(True, True)
            device.process_message(self._response(body))
            assert set(device._bb_airflow_pending.entries) == {vertical, horizontal}
            body[7] = 0x03
            device.process_message(self._response(body))
            assert set(device._bb_airflow_pending.entries) == {horizontal}

            send.side_effect = ConnectionResetError
            with pytest.raises(ConnectionResetError):
                device.set_attribute(horizontal, False)
            send.side_effect = self._confirm_central_airflow_send
            device.set_target_temperature(22.5, None)
            assert send.call_args.args[0].body[7] & 0x0F == 0x0F

            clock.return_value = 110
            device.set_target_temperature(22.5, None)
            assert send.call_args.args[0].body[7] & 0x0F == 0x03
            device.process_message(self._response(body))
            assert not device._bb_airflow_pending.entries

    def test_central_airflow_queued_write_refreshes_shared_flags(self) -> None:
        """A queued swing write must not restart fresh air after an X20 update."""
        device = self._make_device("22396569", 1)
        device._writer = Mock()
        loop = Mock()
        device._stream_loop = loop
        body = bytearray(6 + 38)
        body[:6] = bytearray([0xBB, 0, 0, 0, 0, ListTypes.X11])
        body[10] = 0x08
        body[42] = 0x80
        device.process_message(self._response(body))

        with patch.object(MideaDevice, "_build_send") as send:
            device.set_swing(True, True)
            callback, *args = loop.call_soon_threadsafe.call_args.args
            send.assert_not_called()
            body[5] = ListTypes.X20
            body[10] = 0x01
            body[42] = 0
            device.process_message(self._response(body))
            callback(*args)

        command = send.call_args.args[0]
        assert command.body[10] == 0x01
        assert command.body[42] == 0x08
        assert command.body[7] & 0x0F == 0x0F

    def test_central_airflow_stale_connection_drops_queued_write(self) -> None:
        """A command queued on an old stream cannot affect a later stream."""
        device = self._make_device("22396569", 1)
        old_writer = Mock()
        loop = Mock()
        device._writer = old_writer
        device._stream_loop = loop
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.set_swing(True, True)
            callback, *args = loop.call_soon_threadsafe.call_args.args
            send.assert_not_called()

            device._writer = Mock()
            device._stream_loop = None
            callback(*args)
            send.assert_not_called()
            device.set_target_temperature(22.5, None)
            assert send.call_args.args[0].body[7] & 0x0F == 0

    def test_central_airflow_scheduled_write_failure(self) -> None:
        """Close a failing stream and carry only writes it has sent."""
        device = self._make_device("22396569", 1)
        device._writer = Mock()
        loop = Mock()
        device._stream_loop = loop
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.set_swing(True, True)
            callback, *args = loop.call_soon_threadsafe.call_args.args
            with patch("midealan.devices.ac._running_loop", return_value=loop):
                callback(*args)
                assert send.call_args.args[0].body[7] & 0x0F == 0x0F
                device.set_target_temperature(22.5, None)
                assert send.call_args.args[0].body[7] & 0x0F == 0x0F

            send.side_effect = ConnectionResetError
            device.set_swing(False, False)
            callback, *args = loop.call_soon_threadsafe.call_args.args
            with patch.object(device, "close_socket") as close:
                callback(*args)
                close.assert_called_once()

    def test_central_airflow_cloud_does_not_reuse_queued_intent(self) -> None:
        """A deferred cloud submission cannot change a later full-state write."""
        device = self._make_device("22396569", 1)
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.set_swing(True, True)
            assert send.call_args.args[0].body[7] & 0x0F == 0x0F
            device.set_target_temperature(22.5, None)
            assert send.call_args.args[0].body[7] & 0x0F == 0

    def test_central_airflow_preserves_unlisted_grade(self) -> None:
        """Preserve the reported nibble through an unrelated full-state write."""
        device = self._make_device("22396569", 1)
        body = bytearray([0xBB, 0x50, 0, 0xFF, 0xFF, 0x11]) + bytearray(74)
        body[35] = 0x68
        device.process_message(self._response(body))
        assert device.get_attribute(DeviceAttributes.wind_lr_angle) is None
        assert device.get_attribute(DeviceAttributes.wind_ud_angle) is None
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.set_target_temperature(22.5, None)
            assert send.call_args.args[0].body[35] == 0x68

    @staticmethod
    def _confirm_central_airflow_send(
        _message: MessageSubProtocolSet,
        _query: bool,
        on_sent: Callable[[], None] | None,
        **_kwargs: bool,
    ) -> None:
        if on_sent is not None:
            on_sent()

    def test_central_airflow_lan_callback_keeps_newer_write(self) -> None:
        """A chained write sees earlier intent and owns the new pending state."""
        device = self._make_device("22396569", 1)
        device._writer = Mock()
        cmd = device.make_subprotocol_message_set()
        cmd.swing_vertical = True
        with patch.object(
            MideaDevice,
            "_build_send",
            side_effect=self._confirm_central_airflow_send,
        ) as send:
            device.build_send(
                cmd,
                on_sent=lambda: device.set_attribute(
                    DeviceAttributes.swing_horizontal,
                    True,
                ),
            )
            assert send.call_args.args[0].body[7] & 0x0F == 0x0F
            device.set_target_temperature(22.5, None)
            assert send.call_args.args[0].body[7] & 0x0F == 0x0F

    def test_central_airflow_lan_write_cannot_fall_back_to_cloud(self) -> None:
        """Only the LAN transport may send an already-scheduled LAN command."""
        device = self._make_device("22396569", 1)
        device._writer = Mock()
        device._cloud_send_factory = Mock()
        with patch.object(device, "send_message") as send:
            device.set_swing(True, True)
            send.assert_called_once()
            device._cloud_send_factory.assert_not_called()

    def test_self_clean_syncs_from_self_clean_active(self) -> None:
        """Test that self_clean attribute tracks self_clean_active status reports."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.power = False
            mock_message.fresh_air_power = False
            mock_message.fresh_air_fan_speed = 0
            mock_message.fresh_air_1 = None
            mock_message.fresh_air_2 = None
            mock_message.swing_vertical = False
            mock_message.indoor_temperature = None
            mock_message.outdoor_temperature = None
            mock_message.indoor_humidity = None
            mock_message.total_energy_consumption = None
            mock_message.current_energy_consumption = None
            mock_message.realtime_power = None

            mock_message.self_clean_active = True
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.self_clean.value] is True
            assert self.device.attributes[DeviceAttributes.self_clean] is True

            mock_message.self_clean_active = False
            result = self.device.process_message(b"")
            assert result[DeviceAttributes.self_clean.value] is False
            assert self.device.attributes[DeviceAttributes.self_clean] is False

    def test_self_clean_ignores_stale_status_after_set(self) -> None:
        """Test stale self-clean status does not undo a pending command."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.power = False
            mock_message.fresh_air_power = False
            mock_message.fresh_air_fan_speed = 0
            mock_message.fresh_air_1 = None
            mock_message.fresh_air_2 = None
            mock_message.swing_vertical = False
            mock_message.indoor_temperature = None
            mock_message.outdoor_temperature = None
            mock_message.indoor_humidity = None
            mock_message.total_energy_consumption = None
            mock_message.current_energy_consumption = None
            mock_message.realtime_power = None
            del mock_message.self_clean

            self.device._pending_self_clean = (True, 100.0)
            mock_message.self_clean_active = False
            with patch("midealan.devices.ac.time.monotonic", return_value=101.0):
                result = self.device.process_message(b"")

            assert DeviceAttributes.self_clean.value not in result
            assert self.device.attributes[DeviceAttributes.self_clean] is False
            assert self.device._pending_self_clean == (True, 100.0)

            mock_message.self_clean_active = True
            with patch("midealan.devices.ac.time.monotonic", return_value=102.0):
                result = self.device.process_message(b"")

            assert result[DeviceAttributes.self_clean.value] is True
            assert self.device.attributes[DeviceAttributes.self_clean] is True
            assert self.device._pending_self_clean is None

    def test_self_clean_accepts_status_after_refresh_interval(self) -> None:
        """Test stale-status guard expires after the configured refresh interval."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.power = False
            mock_message.fresh_air_power = False
            mock_message.fresh_air_fan_speed = 0
            mock_message.fresh_air_1 = None
            mock_message.fresh_air_2 = None
            mock_message.swing_vertical = False
            mock_message.indoor_temperature = None
            mock_message.outdoor_temperature = None
            mock_message.indoor_humidity = None
            mock_message.total_energy_consumption = None
            mock_message.current_energy_consumption = None
            mock_message.realtime_power = None
            del mock_message.self_clean

            self.device.set_refresh_interval(5)
            self.device._pending_self_clean = (True, 100.0)
            mock_message.self_clean_active = False
            with patch("midealan.devices.ac.time.monotonic", return_value=106.0):
                result = self.device.process_message(b"")

            assert result[DeviceAttributes.self_clean.value] is False
            assert self.device.attributes[DeviceAttributes.self_clean] is False
            assert self.device._pending_self_clean is None

    def test_self_clean_accepts_status_at_refresh_interval_boundary(self) -> None:
        """Test stale-status guard expires exactly at the refresh interval."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.power = False
            mock_message.fresh_air_power = False
            mock_message.fresh_air_fan_speed = 0
            mock_message.fresh_air_1 = None
            mock_message.fresh_air_2 = None
            mock_message.swing_vertical = False
            mock_message.indoor_temperature = None
            mock_message.outdoor_temperature = None
            mock_message.indoor_humidity = None
            mock_message.total_energy_consumption = None
            mock_message.current_energy_consumption = None
            mock_message.realtime_power = None
            del mock_message.self_clean

            self.device.set_refresh_interval(5)
            self.device._pending_self_clean = (True, 100.0)
            mock_message.self_clean_active = False
            with patch("midealan.devices.ac.time.monotonic", return_value=105.0):
                result = self.device.process_message(b"")

            assert result[DeviceAttributes.self_clean.value] is False
            assert self.device.attributes[DeviceAttributes.self_clean] is False
            assert self.device._pending_self_clean is None

    def test_set_self_clean_updates_status_after_send(self) -> None:
        """Test self-clean command publishes its requested state after sending."""
        updates: list[dict[str, bool]] = []
        self.device.register_update(updates.append)

        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.self_clean, True)

        mock_build_send.assert_called_once()
        assert self.device.attributes[DeviceAttributes.self_clean] is True
        assert updates == [{DeviceAttributes.self_clean.value: True}]
        assert self.device._pending_self_clean is not None
        assert self.device._pending_self_clean[0] is True

    def test_set_self_clean_does_not_update_when_send_fails(self) -> None:
        """Test a failed self-clean command does not publish the requested state."""
        updates: list[dict[str, bool]] = []
        self.device.register_update(updates.append)

        with (
            patch.object(
                self.device,
                "build_send",
                side_effect=OSError("send failed"),
            ),
            pytest.raises(OSError, match="send failed"),
        ):
            self.device.set_attribute(DeviceAttributes.self_clean, True)

        assert self.device.attributes[DeviceAttributes.self_clean] is False
        assert updates == []
        assert self.device._pending_self_clean is None

    def test_ieco_in_initial_attributes(self) -> None:
        """Test iECO defaults to off and gear 1."""
        assert self.device.attributes[DeviceAttributes.ieco] is False
        assert self.device._ieco_number == 1

    def test_set_ieco_echoes_reported_number(self) -> None:
        """Test setting iECO builds a PropertiesSet echoing the last gear."""
        self.device._ieco_number = 3
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.ieco.value, True)

        message = mock_build_send.call_args[0][0]
        assert message.ieco is True
        assert message.ieco_number == 3

    def test_set_ieco_off(self) -> None:
        """Test turning iECO off builds a PropertiesSet with ieco False."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.ieco.value, False)

        message = mock_build_send.call_args[0][0]
        assert message.ieco is False

    def test_set_cool_power_saving(self) -> None:
        """Test the vendor 0x0089 cool power saving property set."""
        with patch.object(self.device, "build_send") as mock_build_send:
            self.device.set_attribute(DeviceAttributes.cool_power_saving.value, True)
        message = mock_build_send.call_args[0][0]
        assert isinstance(message, PropertiesSet)
        assert message.cool_power_saving is True

    def test_process_message_captures_ieco_state_and_number(self) -> None:
        """Test process_message publishes iECO state and records its gear."""
        with patch("midealan.devices.ac.MessageACResponse") as mock_message_response:
            mock_message = mock_message_response.return_value
            mock_message.used_subprotocol = False
            mock_message.fresh_air_power = False
            mock_message.ieco = True
            mock_message.ieco_number = 5

            result = self.device.process_message(b"")

        assert result[DeviceAttributes.ieco.value] is True
        assert self.device._ieco_number == 5

    def test_invalid_customize_format(self) -> None:
        """Test invalid customize format."""
        self.device.set_customize("{")

    def test_customize_capabilities_legacy_dict_format(self) -> None:
        """Test customize with legacy dict format converts to array format."""
        customize_str = """{
            "capabilities": {
                "modes": {"heat": true, "cool": true, "dry": false, "auto": true},
                "fan_speeds": {
                    "silent": false, "low": true, "medium": true, "high": true
                },
                "swing_modes": {"vertical": true, "horizontal": false, "both": true}
            }
        }"""
        self.device.set_customize(customize_str)

        # Legacy dict format should be converted to array format
        assert self.device.capabilities["modes"] == ["heat", "cool", "auto"]
        assert self.device.capabilities["fan_speeds"] == ["low", "medium", "high"]
        assert self.device.capabilities["swing_modes"] == ["vertical", "both"]

    def test_customize_capabilities_array_format(self) -> None:
        """Test customize with array format works directly."""
        customize_str = """{
            "capabilities": {
                "modes": ["heat", "cool"],
                "fan_speeds": ["low", "high", "auto"],
                "swing_modes": ["vertical"]
            }
        }"""
        self.device.set_customize(customize_str)

        # Array format should be used as-is
        assert self.device.capabilities["modes"] == ["heat", "cool"]
        assert self.device.capabilities["fan_speeds"] == ["low", "high", "auto"]
        assert self.device.capabilities["swing_modes"] == ["vertical"]

    def test_customize_capabilities_invalid_format_skipped(self) -> None:
        """Test customize with invalid format is skipped with warning."""
        customize_str = """{
            "capabilities": {
                "modes": "invalid_string_not_dict_or_list",
                "fan_speeds": 123,
                "other_capability": true
            }
        }"""
        self.device.set_customize(customize_str)

        # Invalid formats should be skipped and not set
        assert "modes" not in self.device._customize_capabilities
        assert "fan_speeds" not in self.device._customize_capabilities
        # Other valid capabilities should still be set
        assert self.device._customize_capabilities.get("other_capability") is True

    def test_customize_capabilities_mixed_valid_invalid(self) -> None:
        """Test customize with mix of valid and invalid capability formats."""
        customize_str = """{
            "capabilities": {
                "modes": ["heat", "cool"],
                "fan_speeds": "invalid",
                "other_capability": true
            }
        }"""
        self.device.set_customize(customize_str)

        # Valid formats should be applied
        assert self.device.capabilities["modes"] == ["heat", "cool"]
        # Other capabilities should remain as-is
        assert self.device.capabilities["other_capability"] is True

    def test_customize_capabilities_array_with_non_string_elements(self) -> None:
        """Test customize rejects arrays containing non-string elements."""
        customize_str = """{
            "capabilities": {
                "modes": ["heat", 123, "cool"],
                "fan_speeds": [1, 2, 3],
                "other_capability": true
            }
        }"""
        self.device.set_customize(customize_str)

        # Arrays with non-string elements should be rejected and not set
        assert "modes" not in self.device._customize_capabilities
        assert "fan_speeds" not in self.device._customize_capabilities
        # Other valid capabilities should still be set
        assert self.device._customize_capabilities.get("other_capability") is True

    def test_a5_telemetry_never_sets_realtime_power(self) -> None:
        """Test A5 frequency/temperature telemetry does not report power."""
        device = self._make_device("00000Q1A", 0)
        a5 = bytearray.fromhex(
            "a539003900000000da07000000000000030050004b000075231900000000006692",
        )
        status = device.process_message(self._response(a5, message_type=4))
        assert status[DeviceAttributes.target_compressor_frequency] == 57
        assert status[DeviceAttributes.compressor_frequency] == 57
        assert DeviceAttributes.realtime_power not in status
        assert device.attributes[DeviceAttributes.realtime_power] is None

        group44 = bytearray.fromhex(
            "c1210144005eb8004b6200000000000000000000017a",
        )
        status = device.process_message(self._response(group44))
        assert status[DeviceAttributes.realtime_power] == 0
        assert device.attributes[DeviceAttributes.realtime_power] == 0

        status = device.process_message(self._response(a5, message_type=4))
        assert DeviceAttributes.realtime_power not in status
        assert device.attributes[DeviceAttributes.realtime_power] == 0

    def test_c1_group44_power_remains_the_only_power_source(self) -> None:
        """Test A5 never overrides C1 group 0x44 power, zero or non-zero."""
        device = self._make_device("00000Q11", 3)
        group44 = bytearray.fromhex(
            "c1210144005eb8004b6200000000000000000000017a",
        )
        group44[18] = 0x50
        status = device.process_message(self._response(group44))
        assert status[DeviceAttributes.realtime_power] == 5.0
        assert device.attributes[DeviceAttributes.realtime_power] == 5.0

        a5 = bytearray.fromhex(
            "a539003900000000da07000000000000030050004b000075231900000000006692",
        )
        status = device.process_message(self._response(a5, message_type=4))
        assert DeviceAttributes.realtime_power not in status
        assert device.attributes[DeviceAttributes.realtime_power] == 5.0

        group41_off = bytearray.fromhex(
            "c121014100000001da055250424109000000000001a6",
        )
        status = device.process_message(self._response(group41_off))
        assert DeviceAttributes.realtime_power not in status
        assert device.attributes[DeviceAttributes.realtime_power] == 5.0

        group44[18] = 0
        status = device.process_message(self._response(group44))
        assert status[DeviceAttributes.realtime_power] == 0
        assert device.attributes[DeviceAttributes.realtime_power] == 0

        a5_off = bytearray.fromhex(
            "a500000000000000da01000000000000030000004b0000824029000000000052bc",
        )
        status = device.process_message(self._response(a5_off, message_type=4))
        assert DeviceAttributes.realtime_power not in status
        assert device.attributes[DeviceAttributes.realtime_power] == 0


class TestHASupportProperties:
    """Test Home Assistant integration support properties."""

    @pytest.fixture(autouse=True)
    def _setup_device(self) -> None:
        """Set up test device."""
        self.device = MideaACDevice(
            name="Test AC",
            device_id=123456789012345,
            ip_address="192.168.1.100",
            port=6444,
            token="AA" * 40,
            key="BB" * 16,
            device_protocol=ProtocolVersion.V3,
            model="test_model",
            subtype=0,
            customize="",
        )

    def test_supported_hvac_modes_all_modes(self) -> None:
        """Test supported_hvac_modes with all modes available."""
        self.device._capabilities = {
            "modes": ["auto", "cool", "heat", "dry"],
        }
        expected = ["off", "auto", "cool", "heat", "dry"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_hvac_modes_partial_modes(self) -> None:
        """Test supported_hvac_modes with only some modes available."""
        self.device._capabilities = {
            "modes": ["cool", "heat"],
        }
        expected = ["off", "cool", "heat"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_hvac_modes_no_cool(self) -> None:
        """Test supported_hvac_modes for heat-only device."""
        self.device._capabilities = {
            "modes": ["heat", "auto"],
        }
        expected = ["off", "auto", "heat"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_hvac_modes_with_fan_only(self) -> None:
        """Test supported_hvac_modes includes fan_only when enabled in customize."""
        self.device._capabilities = {
            "modes": ["cool", "heat"],
        }
        self.device._customize_capabilities = {
            "fan_only": True,
        }
        expected = ["off", "cool", "heat", "fan_only"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_hvac_modes_empty_capabilities(self) -> None:
        """Test supported_hvac_modes with empty capabilities.

        Returns default full set.
        """
        self.device._capabilities = {}
        expected = ["off", "auto", "cool", "heat", "dry"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_hvac_modes_customize_override(self) -> None:
        """Test supported_hvac_modes respects customize overrides."""
        self.device._capabilities = {
            "modes": ["auto", "cool", "heat", "dry"],
        }
        self.device._customize_capabilities = {
            "modes": ["cool", "heat"],
        }
        # customize overrides B5 capabilities
        expected = ["off", "cool", "heat"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_fan_modes_all_speeds(self) -> None:
        """Test supported_fan_modes with all speeds available."""
        self.device._capabilities = {
            "fan_speeds": ["auto", "silent", "low", "medium", "high", "custom"],
        }
        expected = ["auto", "silent", "low", "medium", "high", "custom"]
        assert self.device.supported_fan_modes == expected

    def test_supported_fan_modes_partial_speeds(self) -> None:
        """Test supported_fan_modes with only some speeds available."""
        self.device._capabilities = {
            "fan_speeds": ["auto", "low", "high"],
        }
        expected = ["auto", "low", "high"]
        assert self.device.supported_fan_modes == expected

    def test_supported_fan_modes_no_silent(self) -> None:
        """Test supported_fan_modes without silent speed."""
        self.device._capabilities = {
            "fan_speeds": ["auto", "low", "medium", "high"],
        }
        expected = ["auto", "low", "medium", "high"]
        assert self.device.supported_fan_modes == expected

    def test_supported_fan_modes_empty_capabilities(self) -> None:
        """Test supported_fan_modes with empty capabilities.

        Returns default full set.
        """
        self.device._capabilities = {}
        expected: list[str] = ["auto", "silent", "low", "medium", "high", "custom"]
        assert self.device.supported_fan_modes == expected

    def test_supported_fan_modes_customize_override(self) -> None:
        """Test supported_fan_modes respects customize overrides."""
        self.device._capabilities = {
            "fan_speeds": ["auto", "silent", "low", "medium", "high"],
        }
        self.device._customize_capabilities = {
            "fan_speeds": ["auto", "low", "high"],
        }
        # customize overrides B5 capabilities
        expected = ["auto", "low", "high"]
        assert self.device.supported_fan_modes == expected

    def test_supported_fan_modes_custom_returns_full_set(self) -> None:
        """Test supported_fan_modes returns full set when custom is present."""
        self.device._capabilities = {
            "fan_speeds": ["auto", "custom"],
        }
        # custom in list means return full set
        expected = ["auto", "silent", "low", "medium", "high", "custom"]
        assert self.device.supported_fan_modes == expected

    def test_supported_fan_modes_custom_in_customize(self) -> None:
        """Test supported_fan_modes with custom in customize returns only custom."""
        self.device._customize_capabilities = {
            "fan_speeds": ["custom"],
        }
        # custom in customize is explicit user config, only return what's specified
        expected = ["custom"]
        assert self.device.supported_fan_modes == expected

    def test_supported_swing_modes_both_directions(self) -> None:
        """Test supported_swing_modes with both directions available."""
        self.device._capabilities = {
            "swing_modes": ["vertical", "horizontal"],
        }
        expected = ["off", "vertical", "horizontal", "both"]
        assert self.device.supported_swing_modes == expected

    def test_supported_swing_modes_vertical_only(self) -> None:
        """Test supported_swing_modes with only vertical available."""
        self.device._capabilities = {
            "swing_modes": ["vertical"],
        }
        expected = ["off", "vertical"]
        assert self.device.supported_swing_modes == expected

    def test_supported_swing_modes_horizontal_only(self) -> None:
        """Test supported_swing_modes with only horizontal available."""
        self.device._capabilities = {
            "swing_modes": ["horizontal"],
        }
        expected = ["off", "horizontal"]
        assert self.device.supported_swing_modes == expected

    def test_supported_swing_modes_none(self) -> None:
        """Test supported_swing_modes with no swing support.

        Returns default full set.
        """
        self.device._capabilities = {}
        expected = ["off", "vertical", "horizontal", "both"]
        assert self.device.supported_swing_modes == expected

    def test_supported_swing_modes_customize_override(self) -> None:
        """Test supported_swing_modes respects customize overrides."""
        self.device._capabilities = {
            "swing_modes": ["vertical", "horizontal"],
        }
        self.device._customize_capabilities = {
            "swing_modes": ["vertical"],
        }
        # customize overrides B5 capabilities
        expected = ["off", "vertical"]
        assert self.device.supported_swing_modes == expected

    def test_supported_preset_modes_all_features(self) -> None:
        """Test supported_preset_modes with all features available."""
        self.device._capabilities = {
            "modes": ["auto", "cool", "heat"],  # B5 indicator
            "eco_mode": True,
            "turbo_cool": True,
            "turbo_heat": True,
            "sleep_mode": True,
            "comfort_mode": True,
        }
        expected = ["none", "comfort", "eco", "boost", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_eco_only(self) -> None:
        """Test supported_preset_modes with only eco available."""
        self.device._capabilities = {
            "modes": ["cool"],  # B5 indicator
            "eco_mode": True,
        }
        # comfort and sleep are always available (no B5 flag)
        expected = ["none", "comfort", "eco", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_ieco(self) -> None:
        """Test supported_preset_modes with ieco (independent preset)."""
        self.device._capabilities = {
            "modes": ["cool"],  # B5 indicator
            "ieco": True,
        }
        # comfort and sleep are always available (no B5 flag)
        # ieco is a separate preset from eco
        expected = ["none", "comfort", "sleep", "ieco"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_eco_and_ieco(self) -> None:
        """Test supported_preset_modes with both eco and ieco modes.

        eco_mode and ieco are independent presets (not the same).
        """
        self.device._capabilities = {
            "modes": ["cool"],  # B5 indicator
            "eco_mode": True,
            "ieco": True,
        }
        # comfort and sleep are always available (no B5 flag)
        # eco and ieco are both present as separate presets
        expected = ["none", "comfort", "eco", "sleep", "ieco"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_turbo_cool_only(self) -> None:
        """Test supported_preset_modes with only turbo_cool (maps to boost)."""
        self.device._capabilities = {
            "modes": ["cool"],  # B5 indicator
            "turbo_cool": True,
        }
        # comfort and sleep are always available (no B5 flag)
        expected = ["none", "comfort", "boost", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_turbo_heat_only(self) -> None:
        """Test supported_preset_modes with only turbo_heat (maps to boost)."""
        self.device._capabilities = {
            "modes": ["heat"],  # B5 indicator
            "turbo_heat": True,
        }
        # comfort and sleep are always available (no B5 flag)
        expected = ["none", "comfort", "boost", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_both_turbo(self) -> None:
        """Test supported_preset_modes with both turbo modes (single boost preset)."""
        self.device._capabilities = {
            "modes": ["cool", "heat"],  # B5 indicator
            "turbo_cool": True,
            "turbo_heat": True,
        }
        # comfort and sleep are always available (no B5 flag)
        expected = ["none", "comfort", "boost", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_empty_capabilities(self) -> None:
        """Test supported_preset_modes with empty capabilities.

        Returns default basic set (without B5-only presets).
        """
        self.device._capabilities = {}
        expected = ["none", "comfort", "eco", "boost", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_partial_features(self) -> None:
        """Test supported_preset_modes with some features available."""
        self.device._capabilities = {
            "modes": ["cool"],  # B5 indicator
            "eco_mode": True,
            "sleep_mode": True,
        }
        # comfort and sleep are always available (no B5 flag)
        expected = ["none", "comfort", "eco", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_customize_priority(self) -> None:
        """Test supported_preset_modes with customize override."""
        self.device._capabilities = {
            "modes": ["cool"],
            "eco_mode": True,
        }
        self.device._customize_capabilities = {
            "eco_mode": False,  # Disable eco via customize
            "turbo_cool": True,  # Enable boost via customize
        }
        # customize overrides B5 capabilities
        expected = ["none", "comfort", "boost", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_customize_with_ieco(self) -> None:
        """Test supported_preset_modes customize with ieco."""
        self.device._customize_capabilities = {
            "ieco": True,
            "comfort_mode": False,  # Disable comfort
        }
        # customize controls all presets
        expected = ["none", "sleep", "ieco"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_customize_enable_eco(self) -> None:
        """Test supported_preset_modes customize enables eco."""
        self.device._customize_capabilities = {
            "eco_mode": True,  # Enable eco via customize
            "sleep_mode": True,  # Explicitly enable sleep
        }
        # customize with eco and explicit sleep
        expected = ["none", "comfort", "eco", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_supported_preset_modes_customize_disable_sleep(self) -> None:
        """Test supported_preset_modes customize disables sleep."""
        self.device._customize_capabilities = {
            "sleep_mode": False,  # Explicitly disable sleep
        }
        # customize with sleep disabled
        expected = ["none", "comfort"]
        assert self.device.supported_preset_modes == expected

    def test_supported_hvac_modes_customize_with_fan_only(self) -> None:
        """Test supported_hvac_modes customize modes with fan_only enabled."""
        self.device._customize_capabilities = {
            "modes": ["cool", "heat"],
            "fan_only": True,
        }
        # customize modes + fan_only enabled
        expected = ["off", "cool", "heat", "fan_only"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_hvac_modes_default_with_fan_only(self) -> None:
        """Test supported_hvac_modes default set with fan_only enabled."""
        self.device._capabilities = {}
        self.device._customize_capabilities = {
            "fan_only": True,
        }
        # default full set + fan_only (no modes in customize or B5)
        expected = ["off", "auto", "cool", "heat", "dry", "fan_only"]
        assert self.device.supported_hvac_modes == expected

    def test_supported_swing_modes_customize_horizontal_only(self) -> None:
        """Test supported_swing_modes customize with horizontal only."""
        self.device._customize_capabilities = {
            "swing_modes": ["horizontal"],
        }
        expected = ["off", "horizontal"]
        assert self.device.supported_swing_modes == expected

    def test_supported_swing_modes_customize_both(self) -> None:
        """Test supported_swing_modes customize with both directions."""
        self.device._customize_capabilities = {
            "swing_modes": ["vertical", "horizontal"],
        }
        expected = ["off", "vertical", "horizontal", "both"]
        assert self.device.supported_swing_modes == expected

    def test_supported_preset_modes_b5_without_modes_key(self) -> None:
        """Test supported_preset_modes B5 capabilities without modes key.

        Falls through to default basic set.
        """
        self.device._capabilities = {
            "eco_mode": True,  # capabilities present but no "modes" key
        }
        # No "modes" key means not a valid B5 preset indicator
        # falls through to default basic set
        expected = ["none", "comfort", "eco", "boost", "sleep"]
        assert self.device.supported_preset_modes == expected

    def test_build_query_single_capability_batch(self) -> None:
        """Test build_query builds one PropertiesCapsQuery for the real pool.

        The allowlist limits the dynamic pool to at most 11 tags today, so a
        realistic device fills only the first batch (PropertiesCapsQuery).
        """
        self.device._used_subprotocol = False
        capabilities = cast(
            "dict[str, CapabilityValue]",
            {
                "self_clean": True,
                "rate_select": True,
                "out_silent": True,
                "ieco": True,
                "sound": True,
                "anion": True,
                "gentle_wind_sense": True,
                "temperature": True,  # capability-only, excluded from B1
                "indirect_wind": True,  # default property, excluded
                "fresh_air_1": True,  # default property, excluded
            },
        )
        self.device._capabilities = capabilities
        queries = self.device.build_query()

        batch1 = [q for q in queries if isinstance(q, PropertiesCapsQuery)]
        batch2 = [q for q in queries if isinstance(q, PropertiesCapsQuery1)]
        assert len(batch1) == 1
        # Real pool never exceeds one batch, so batch 2 is not built.
        assert len(batch2) == 0
        # Decode the queried tags from the body: [count, lo, hi, lo, hi, ...].
        body = batch1[0]._body
        queried = {body[i] | (body[i + 1] << 8) for i in range(1, len(body), 2)}
        # Capability-only tag must never leak into the B1 query.
        assert int(CapabilityTag.temperature) not in queried
        assert int(CapabilityTag.self_clean) in queried

    def test_build_query_debug_log_lists_property_names(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test build_query debug logs list the actual property names per query."""
        self.device._used_subprotocol = False
        self.device._capabilities = cast(
            "dict[str, CapabilityValue]",
            {"self_clean": True, "sound": True},
        )
        with caplog.at_level(logging.DEBUG):
            self.device.build_query()

        debug_messages = [
            record.message
            for record in caplog.records
            if record.levelno == logging.DEBUG
        ]
        joined = "\n".join(debug_messages)
        # Default query logs count and each default property by name.
        assert "PropertiesDefaultQuery: 8 properties" in joined
        assert "indirect_wind(0x0042)" in joined
        # Capability batch logs count and its collected properties by name.
        assert "PropertiesCapsQuery: 2 properties" in joined
        assert "self_clean(0x0039)" in joined
        assert "sound(0x022C)" in joined

    def test_build_query_with_two_capability_batches(self) -> None:
        """Test build_query splits an oversized pool into two batches.

        The dynamic pool cannot exceed one batch with the current allowlist, so
        the collector is patched to simulate future growth past the batch-1
        limit.
        """
        self.device._used_subprotocol = False
        self.device._capabilities = cast(
            "dict[str, CapabilityValue]",
            {"self_clean": True},
        )
        # 15 synthetic property tags -> batch 1 (9) + batch 2 (6).
        pool = list(range(0x0300, 0x0300 + 15))
        with patch(
            "midealan.devices.ac._PropertiesCapsQueryBase"
            ".collect_capability_properties",
            return_value=pool,
        ):
            queries = self.device.build_query()

        batch1 = [q for q in queries if isinstance(q, PropertiesCapsQuery)]
        batch2 = [q for q in queries if isinstance(q, PropertiesCapsQuery1)]
        assert len(batch1) == 1
        assert len(batch2) == 1
        assert batch1[0]._body[0] == 9  # first 9 properties
        assert batch2[0]._body[0] == 6  # remaining 6 properties

    def test_build_query_warns_on_excessive_properties(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test build_query warns when the pool exceeds total batch capacity."""
        self.device._used_subprotocol = False
        self.device._capabilities = cast(
            "dict[str, CapabilityValue]",
            {"self_clean": True},
        )
        # 30 synthetic tags exceed the 18-tag (2 x 9) capacity.
        pool = list(range(0x0300, 0x0300 + 30))
        with (
            patch(
                "midealan.devices.ac._PropertiesCapsQueryBase"
                ".collect_capability_properties",
                return_value=pool,
            ),
            caplog.at_level(logging.WARNING),
        ):
            queries = self.device.build_query()

        # Only two batches are built; excess tags are dropped.
        batch1 = [q for q in queries if isinstance(q, PropertiesCapsQuery)]
        batch2 = [q for q in queries if isinstance(q, PropertiesCapsQuery1)]
        assert len(batch1) == 1
        assert len(batch2) == 1
        warning_messages = [
            record.message
            for record in caplog.records
            if record.levelno == logging.WARNING
        ]
        assert any("exceed" in msg.lower() for msg in warning_messages)


# Frames captured from a BB-only 0xAC appliance (model 223J6397, subtype 1)
# that answers the subprotocol queries and no B5/0x41 query.
_BB_QUERY_10_REPLY = (
    "aa82ac00000000000803bb7800ffff10d4f7d4f7050000860b92099209007d00000000"
    "8000008000000000000000355164020eb5860b0000000000000001000000003cf60000"
    "000092090000000000000c0000000000000000000000ff280a00363030303030010430"
    "3004000000000000000000000000000045000100000000007c44"
)
_BB_QUERY_11_REPLY = (
    "aa5aac00000000000803bb5000ffff1100800000000251663200000000320001010001"
    "630c513266000400000000000000000000000000000000000000000000000000400000"
    "01e000004000030028280030000000000000a51c"
)
_BB_QUERY_30_REPLY = (
    "aa6aac00000000000803bb6000ffff3000ff050c03f609f609210000c00001a1000099"
    "000000000001000000f000a63e00f00000686700050000640080100000000000000000"
    "0000000000000000000000000000000000001700000000ff450000000000002d75"
)
