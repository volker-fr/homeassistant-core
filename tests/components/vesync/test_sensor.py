"""Tests for the sensor module."""

from copy import copy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import (
    MockConfigEntry,
    async_fire_time_changed,
    async_load_json_object_fixture,
)
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMocker
from pyvesync.base_devices.fan_base import FanState
from pyvesync.const import AirQualityLevel, ProductTypes
from pyvesync.devices.vesyncpurifier import VeSyncAirBypass, VeSyncAirEleva
from syrupy.assertion import SnapshotAssertion

from homeassistant.components.fan import DOMAIN as FAN_DOMAIN
from homeassistant.components.sensor import DOMAIN as SENSOR_DOMAIN
from homeassistant.components.vesync.const import (
    DOMAIN,
    UPDATE_INTERVAL,
    UPDATE_INTERVAL_DEVICES,
)
from homeassistant.const import (
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    EntityCategory,
    Platform,
)
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import device_registry as dr, entity_registry as er

from .common import (
    ALL_DEVICE_NAMES,
    ENTITY_HUMIDIFIER_HUMIDITY,
    mock_devices_response,
    mock_firmware,
)


@pytest.mark.freeze_time("2026-11-16 12:00:00+00:00")
@pytest.mark.parametrize("device_name", ALL_DEVICE_NAMES)
async def test_sensor_state(
    hass: HomeAssistant,
    snapshot: SnapshotAssertion,
    config_entry: MockConfigEntry,
    device_registry: dr.DeviceRegistry,
    entity_registry: er.EntityRegistry,
    aioclient_mock: AiohttpClientMocker,
    device_name: str,
) -> None:
    """Test the resulting setup state is as expected for the platform."""

    # Configure the API devices call for device_name
    mock_devices_response(aioclient_mock, device_name)

    # setup platform - only including the named device
    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    # Check device registry
    devices = dr.async_entries_for_config_entry(device_registry, config_entry.entry_id)
    assert devices == snapshot(name="devices")

    # Check entity registry
    entities = [
        entity
        for entity in er.async_entries_for_config_entry(
            entity_registry, config_entry.entry_id
        )
        if entity.domain == SENSOR_DOMAIN
    ]
    assert entities == snapshot(name="entities")

    # Check states
    for entity in entities:
        assert hass.states.get(entity.entity_id) == snapshot(name=entity.entity_id)


@pytest.mark.parametrize(
    ("cook_status", "expected_state"),
    [
        pytest.param(None, "unknown", id="missing"),
        pytest.param("appointing", "appointing", id="appointing"),
    ],
)
async def test_cook_status(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    cook_status: str | None,
    expected_state: str,
) -> None:
    """Test cook status values supported by the integration."""
    mock_devices_response(
        aioclient_mock,
        "CS158-AF Air Fryer Cooking",
        details_override={"cookStatus": cook_status},
    )

    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    state = hass.states.get("sensor.cs158_af_air_fryer_cooking_cooking_status")
    assert state is not None
    assert state.state == expected_state


@pytest.mark.parametrize(
    ("work_chamber", "expected_state"),
    [
        pytest.param(0, STATE_UNKNOWN, id="idle"),
        pytest.param(1, "basket_1", id="basket_1"),
        pytest.param(2, "basket_2", id="basket_2"),
        pytest.param(3, "grandzone", id="grandzone"),
        pytest.param(4, "both", id="both"),
    ],
)
async def test_active_basket(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    work_chamber: int,
    expected_state: str,
) -> None:
    """Test the basket reported as in use."""
    mock_devices_response(
        aioclient_mock,
        "Dual Air Fryer",
        details_override={"workChamber": work_chamber},
    )

    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    state = hass.states.get("sensor.dual_air_fryer_active_basket")
    assert state is not None
    assert state.state == expected_state


@pytest.mark.freeze_time("2026-11-16 12:00:00.400+00:00")
@pytest.mark.parametrize(
    ("device_name", "entity_id", "expected_state"),
    [
        pytest.param(
            "Dual Air Fryer",
            "sensor.dual_air_fryer_basket_1_cooking_end",
            "2026-11-16T12:19:00+00:00",
            id="dual_cooking",
        ),
        pytest.param(
            "Dual Air Fryer",
            "sensor.dual_air_fryer_basket_2_cooking_end",
            "unknown",
            id="dual_standby",
        ),
        pytest.param(
            "CS158-AF Air Fryer Cooking",
            "sensor.cs158_af_air_fryer_cooking_cooking_end",
            "2026-11-16T12:10:00+00:00",
            id="single_cooking",
        ),
        pytest.param(
            "CS158-AF Air Fryer Standby",
            "sensor.cs158_af_air_fryer_standby_cooking_end",
            "unknown",
            id="single_standby",
        ),
    ],
)
async def test_cook_end_time(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    device_name: str,
    entity_id: str,
    expected_state: str,
) -> None:
    """Test the cook end time is the last update plus the remaining time."""
    mock_devices_response(aioclient_mock, device_name)

    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == expected_state


@pytest.mark.freeze_time("2026-11-16 12:00:00.400+00:00")
async def test_cook_end_time_across_updates(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Test the cook end time across updates: kept, moved, unknown when paused, fresh on resume."""
    device_name = "CS158-AF Air Fryer Cooking"
    entity_id = "sensor.cs158_af_air_fryer_cooking_cooking_end"
    mock_devices_response(aioclient_mock, device_name)

    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == "2026-11-16T12:10:00+00:00"
    last_changed = state.last_changed

    async def refresh(minutes_left: int, status: str = "cooking") -> State | None:
        """Poll the fryer 61 s later: a minute less drifts the estimate by 1 s."""
        aioclient_mock.clear_requests()
        mock_devices_response(
            aioclient_mock,
            device_name,
            details_override={"cookLastTime": minutes_left, "cookStatus": status},
        )
        freezer.tick(timedelta(seconds=UPDATE_INTERVAL + 1))
        async_fire_time_changed(hass)
        await hass.async_block_till_done(wait_background_tasks=True)
        return hass.states.get(entity_id)

    # Each poll a minute less: the drift is ignored, no new state.
    for minutes_left in (9, 8, 7, 6):
        state = await refresh(minutes_left)
        assert state is not None
        assert state.state == "2026-11-16T12:10:00+00:00"
        assert state.last_changed == last_changed

    # The countdown slips by a minute, then by two: the end time moves.
    state = await refresh(6)
    assert state is not None
    assert state.state == "2026-11-16T12:10:00+00:00"
    state = await refresh(6)
    assert state is not None
    assert state.state == "2026-11-16T12:12:06+00:00"

    # Paused: unknown, as the end time keeps moving while paused.
    state = await refresh(6, "cookStop")
    assert state is not None
    assert state.state == STATE_UNKNOWN

    # Resumed: a fresh end time, although within the variance of the last one.
    state = await refresh(5)
    assert state is not None
    assert state.state == "2026-11-16T12:13:08+00:00"


@pytest.mark.parametrize(
    ("aq_level", "expected_state"),
    [
        pytest.param(AirQualityLevel.POOR, "poor", id="poor"),
        pytest.param(AirQualityLevel.UNKNOWN, STATE_UNKNOWN, id="unknown"),
    ],
)
async def test_air_quality(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    aq_level: AirQualityLevel,
    expected_state: str,
) -> None:
    """Test air quality levels, with an unknown level reported as unknown."""
    mock_devices_response(
        aioclient_mock,
        "Air Purifier Vital 200S",
        details_override={"AQLevel": aq_level.value},
    )

    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    state = hass.states.get("sensor.air_purifier_vital_200s_air_quality")
    assert state is not None
    assert state.state == expected_state


async def test_fan_air_quality(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    freezer: FrozenDateTimeFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discover a fan's air quality when it first reports a rating."""
    mock_devices_response(aioclient_mock, "SmartTowerFan")
    monkeypatch.setattr(FanState, "air_quality_string", None, raising=False)
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    entity_id = "sensor.smarttowerfan_air_quality"
    assert hass.states.get(entity_id) is None

    monkeypatch.setattr(FanState, "air_quality_string", "good")
    freezer.tick(timedelta(seconds=UPDATE_INTERVAL + 1))
    async_fire_time_changed(hass)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass.states.is_state(entity_id, "good")


async def test_humidity(
    hass: HomeAssistant, humidifier_config_entry: MockConfigEntry
) -> None:
    """Test the state of humidity sensor entity."""

    assert hass.states.get(ENTITY_HUMIDIFIER_HUMIDITY).state == "35"


@pytest.mark.freeze_time("2026-11-16 12:00:00+00:00")
@pytest.mark.parametrize(
    ("device_fixture", "details_fixture", "expected_sensors"),
    [
        pytest.param(
            "eleva-300x-device.json",
            "eleva-300x-detail.json",
            {
                "aqi": ("20", None, "aqi", "measurement", None),
                "carbon-filter-life": (
                    "86",
                    "%",
                    None,
                    "measurement",
                    EntityCategory.DIAGNOSTIC,
                ),
                "pre-filter-life": (
                    "0",
                    "%",
                    None,
                    "measurement",
                    EntityCategory.DIAGNOSTIC,
                ),
                "filter-remaining-days": (
                    "686",
                    "d",
                    "duration",
                    "measurement",
                    EntityCategory.DIAGNOSTIC,
                ),
            },
            id="eleva_300x",
        ),
        pytest.param(
            "eleva-500x-device.json",
            "eleva-500x-detail.json",
            # pyvesync 3.6.0's derived 500X fixture reports AQI 150.
            {"aqi": ("150", None, "aqi", "measurement", None)},
            id="eleva_500x",
        ),
    ],
)
async def test_eleva_sensor_state(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    entity_registry: er.EntityRegistry,
    device_fixture: str,
    details_fixture: str,
    expected_sensors: dict[
        str,
        tuple[str, str | None, str | None, str | None, EntityCategory | None],
    ],
) -> None:
    """Test Eleva sensors from API responses through Home Assistant setup."""
    device = await async_load_json_object_fixture(hass, device_fixture, DOMAIN)
    details = await async_load_json_object_fixture(hass, details_fixture, DOMAIN)
    aioclient_mock.post(
        "https://smartapi.vesync.com/cloud/v1/deviceManaged/devices",
        json={
            "traceId": "1234",
            "code": 0,
            "msg": None,
            "module": None,
            "stacktrace": None,
            "result": {"total": 1, "pageSize": 1, "pageNo": 1, "list": [device]},
        },
    )
    aioclient_mock.post(
        "https://smartapi.vesync.com/cloud/v2/deviceManaged/bypassV2", json=details
    )
    mock_firmware(aioclient_mock)
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    for key, (
        value,
        unit,
        device_class,
        state_class,
        category,
    ) in expected_sensors.items():
        entity_id = entity_registry.async_get_entity_id(
            SENSOR_DOMAIN, "vesync", f"{device['cid']}-{key}"
        )
        assert entity_id is not None
        state = hass.states.get(entity_id)
        assert state is not None
        assert state.state == value
        assert state.attributes.get("unit_of_measurement") == unit
        assert state.attributes.get("device_class") == device_class
        assert state.attributes.get("state_class") == state_class
        assert state.attributes["friendly_name"].endswith(
            {
                "aqi": "Air quality index",
                "carbon-filter-life": "Carbon filter lifetime",
                "pre-filter-life": "Pre-filter lifetime",
                "filter-remaining-days": "Filter remaining time",
            }[key]
        )
        registry_entry = entity_registry.async_get(entity_id)
        assert registry_entry is not None
        assert registry_entry.entity_category == category


async def test_aqi_not_registered_for_other_purifiers(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    manager: MagicMock,
    fan: Mock,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test non-Eleva purifiers do not get an AQI sensor."""
    fan.cid = "otherpurifier"
    fan.sub_device_no = 0
    fan.device_name = "Other Levoit Purifier"
    fan.device_type = "LAP-V102S-AAS"
    fan.product_type = ProductTypes.PURIFIER
    fan.__class__ = VeSyncAirBypass
    fan.fan_levels = [1, 2, 3]
    fan.state = SimpleNamespace(
        connection_status="online",
        device_status="on",
        fan_level=1,
        mode="manual",
        aq_percent=20,
        co2=None,
        voc=None,
        carbon_filter_life=95,
        pre_filter_life=90,
        filter_remain_day=720,
        filter_life=None,
        air_quality_string=None,
        pm1=None,
        pm10=None,
        pm25=None,
    )

    manager._dev_list["air_purifiers"].append(fan)

    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    assert (
        entity_registry.async_get_entity_id(FAN_DOMAIN, "vesync", "otherpurifier0")
        is not None
    )

    assert (
        entity_registry.async_get_entity_id(
            SENSOR_DOMAIN, "vesync", "otherpurifier0-aqi"
        )
        is None
    )


@pytest.fixture
def eleva(fan: Mock) -> Mock:
    """Return an Eleva without its optional readings."""
    fan.__class__ = VeSyncAirEleva
    fan.cid = "missingvalues"
    fan.sub_device_no = 0
    fan.device_name = "Purifier Without Optional Values"
    fan.device_type = "LAP-C341S-WEU"
    fan.fan_levels = [1, 2, 3]
    fan.state = SimpleNamespace(
        connection_status="online",
        device_status="on",
        fan_level=1,
        mode="manual",
        aq_percent=None,
        carbon_filter_life=None,
        pre_filter_life=None,
        filter_remain_day=None,
        filter_life=None,
        air_quality_string=None,
        pm1=None,
        pm10=None,
        pm25=None,
    )

    return fan


async def test_unlisted_air_quality(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    manager: MagicMock,
    eleva: Mock,
) -> None:
    """Discover the sensor but report an unlisted air quality as unknown."""
    eleva.product_type = ProductTypes.PURIFIER
    eleva.state.air_quality_string = "fair"
    manager._dev_list["fans"].append(eleva)

    with patch("homeassistant.components.vesync.PLATFORMS", [Platform.SENSOR]):
        assert await hass.config_entries.async_setup(config_entry.entry_id)
        await hass.async_block_till_done()

    assert hass.states.is_state(
        "sensor.purifier_without_optional_values_air_quality", STATE_UNKNOWN
    )


async def test_optional_air_quality_sensors_absent_when_values_missing(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    manager: MagicMock,
    eleva: Mock,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test optional sensors are not created when device values are missing."""
    manager._dev_list["fans"].append(eleva)

    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    for key in (
        "aqi",
        "carbon-filter-life",
        "pre-filter-life",
        "filter-remaining-days",
    ):
        assert (
            entity_registry.async_get_entity_id(
                SENSOR_DOMAIN, "vesync", f"missingvalues0-{key}"
            )
            is None
        ), f"Sensor unexpectedly registered without a value: {key}"


@pytest.mark.parametrize(
    ("attribute", "key"),
    [
        pytest.param("pm25", "pm25", id="pm25"),
        pytest.param("humidity", "humidity", id="humidity"),
        pytest.param("aq_percent", "aqi", id="aqi"),
        pytest.param("pre_filter_life", "pre-filter-life", id="pre_filter"),
    ],
)
async def test_late_sensor_reading(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    manager: MagicMock,
    eleva: Mock,
    entity_registry: er.EntityRegistry,
    freezer: FrozenDateTimeFactory,
    attribute: str,
    key: str,
) -> None:
    """Discover zero readings and retain the sensor through a reload with no data."""
    manager._dev_list["fans"].append(eleva)
    setattr(eleva.state, attribute, None)
    unique_id = f"missingvalues0-{key}"
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    assert entity_registry.async_get_entity_id(SENSOR_DOMAIN, DOMAIN, unique_id) is None

    async def poll() -> None:
        freezer.tick(timedelta(seconds=UPDATE_INTERVAL + 1))
        async_fire_time_changed(hass)
        await hass.async_block_till_done(wait_background_tasks=True)

    setattr(eleva.state, attribute, 0)
    await poll()
    entity_id = entity_registry.async_get_entity_id(SENSOR_DOMAIN, DOMAIN, unique_id)
    assert entity_id is not None
    assert hass.states.is_state(entity_id, "0")

    setattr(eleva.state, attribute, None)
    await poll()
    assert hass.states.is_state(entity_id, STATE_UNKNOWN)
    assert await hass.config_entries.async_reload(config_entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.is_state(entity_id, STATE_UNKNOWN)

    delattr(eleva.state, attribute)
    assert await hass.config_entries.async_reload(config_entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.is_state(entity_id, STATE_UNKNOWN)

    eleva.state.connection_status = "offline"
    await poll()
    assert hass.states.is_state(entity_id, STATE_UNAVAILABLE)

    eleva.state.connection_status = "online"
    setattr(eleva.state, attribute, 7)
    await poll()
    assert hass.states.is_state(entity_id, "7")


async def test_sensor_after_device_rediscovery(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    manager: MagicMock,
    eleva: Mock,
    outlet: Mock,
    entity_registry: er.EntityRegistry,
    freezer: FrozenDateTimeFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Discover a sensor again after the purifier leaves and rejoins the account."""
    manager._dev_list["outlets"].append(outlet)
    manager._dev_list["fans"].append(eleva)
    eleva.state.pm25 = 6
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    unique_id = "missingvalues0-pm25"
    entity_id = entity_registry.async_get_entity_id(SENSOR_DOMAIN, DOMAIN, unique_id)
    assert entity_id is not None

    assert await hass.config_entries.async_reload(config_entry.entry_id)
    await hass.async_block_till_done()

    manager.get_devices = AsyncMock(
        side_effect=lambda: manager._dev_list["fans"].remove(eleva)
    )
    freezer.tick(timedelta(seconds=UPDATE_INTERVAL_DEVICES))
    async_fire_time_changed(hass)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert entity_registry.async_get_entity_id(SENSOR_DOMAIN, DOMAIN, unique_id) is None

    replacement = copy(eleva)
    replacement.state = copy(eleva.state)
    replacement.state.pm25 = None
    replacement.state.pm1 = 0

    async def update() -> None:
        """Poll while the rejoining device is updating before discovery."""
        freezer.tick(timedelta(seconds=UPDATE_INTERVAL + 1))
        async_fire_time_changed(hass)
        await hass.async_block_till_done(wait_background_tasks=True)
        assert (
            entity_registry.async_get_entity_id(
                SENSOR_DOMAIN, DOMAIN, "missingvalues0-pm1"
            )
            is None
        )

    replacement.update = AsyncMock(side_effect=update)
    manager.get_devices = AsyncMock(
        side_effect=lambda: manager._dev_list["fans"].append(replacement)
    )
    await hass.services.async_call(DOMAIN, "update_devices", {}, blocking=True)
    await hass.async_block_till_done()
    replacement.update.assert_awaited_once()
    assert entity_registry.async_get_entity_id(SENSOR_DOMAIN, DOMAIN, unique_id) is None
    assert (
        entity_registry.async_get_entity_id(SENSOR_DOMAIN, DOMAIN, "missingvalues0-pm1")
        is not None
    )

    replacement.state.pm25 = 4
    freezer.tick(timedelta(seconds=UPDATE_INTERVAL + 1))
    async_fire_time_changed(hass)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass.states.is_state(entity_id, "4")
    assert "already exists" not in caplog.text


async def test_poll_only_while_readings_pending(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    manager: MagicMock,
    eleva: Mock,
    freezer: FrozenDateTimeFactory,
) -> None:
    """With no enabled entities, poll only until the last optional reading arrives."""
    hass.config_entries.async_update_entry(config_entry, pref_disable_new_entities=True)
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    async def poll() -> None:
        freezer.tick(timedelta(seconds=UPDATE_INTERVAL + 1))
        async_fire_time_changed(hass)
        await hass.async_block_till_done(wait_background_tasks=True)

    await poll()
    manager.update_all_devices.assert_not_awaited()

    manager.get_devices = AsyncMock(
        side_effect=lambda: manager._dev_list["fans"].append(eleva)
    )
    await hass.services.async_call(DOMAIN, "update_devices", {}, blocking=True)
    await hass.async_block_till_done()
    manager.update_all_devices.reset_mock()
    eleva.state.aq_percent = 12
    eleva.state.carbon_filter_life = 50
    eleva.state.pre_filter_life = 60
    eleva.state.filter_remain_day = 70
    eleva.state.filter_life = 95
    eleva.state.air_quality_string = "good"
    eleva.state.pm1 = 1
    eleva.state.pm10 = 2
    eleva.state.pm25 = 3
    await poll()
    manager.update_all_devices.assert_awaited_once()
    await poll()
    manager.update_all_devices.assert_awaited_once()


DRYING_END_ENTITY = "sensor.humidifier_6000s_drying_end_time"


def _mock_drying(
    aioclient_mock: AiohttpClientMocker, drying_state: int, remaining: int
) -> None:
    """Mock a 6000S reporting the given drying state and seconds left."""
    mock_devices_response(
        aioclient_mock,
        "Humidifier 6000s",
        details_override={
            "dryingMode": {
                "dryingLevel": 1,
                "autoDryingSwitch": 1,
                "dryingState": drying_state,
                "dryingRemain": remaining,
            }
        },
    )


@pytest.mark.freeze_time("2026-11-16 12:00:00+00:00")
@pytest.mark.parametrize(
    ("drying_state", "expected"),
    [
        pytest.param(1, "2026-11-16T12:27:44+00:00", id="drying"),
        pytest.param(2, STATE_UNKNOWN, id="paused"),
        pytest.param(0, STATE_UNKNOWN, id="done"),
    ],
)
async def test_drying_end_time(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    drying_state: int,
    expected: str,
) -> None:
    """Test the drying end time is only reported while the device is drying."""
    _mock_drying(aioclient_mock, drying_state, 1664)

    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    state = hass.states.get(DRYING_END_ENTITY)
    assert state is not None
    assert state.state == expected


@pytest.mark.freeze_time("2026-11-16 12:00:00+00:00")
async def test_drying_end_time_across_updates(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Test the drying end time holds while the cloud countdown lags behind."""
    _mock_drying(aioclient_mock, 1, 1664)

    await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    state = hass.states.get(DRYING_END_ENTITY)
    assert state is not None
    assert state.state == "2026-11-16T12:27:44+00:00"

    async def refresh(drying_state: int, remaining: int) -> State | None:
        aioclient_mock.clear_requests()
        _mock_drying(aioclient_mock, drying_state, remaining)
        freezer.tick(timedelta(seconds=UPDATE_INTERVAL + 1))
        async_fire_time_changed(hass)
        await hass.async_block_till_done(wait_background_tasks=True)
        return hass.states.get(DRYING_END_ENTITY)

    # The cloud has not lowered the countdown for a few polls: end time holds.
    for _ in range(3):
        state = await refresh(1, 1664)
        assert state is not None
        assert state.state == "2026-11-16T12:27:44+00:00"

    # Paused, for example when the humidifier is turned back on.
    state = await refresh(2, 1400)
    assert state is not None
    assert state.state == STATE_UNKNOWN
