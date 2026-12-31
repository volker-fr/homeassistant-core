"""Support for voltage, power & energy sensors for VeSync outlets."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from typing import Any, Literal, cast, override

from pyvesync.base_devices.fryer_base import FryerState
from pyvesync.base_devices.vesyncbasedevice import VeSyncBaseDevice
from pyvesync.const import (
    RUNNING_STATUSES,
    AirFryerChamber,
    AirFryerFeatures,
    DryingModes,
    HumidifierFeatures,
    TemperatureUnits,
    TimeUnits,
)
from pyvesync.device_container import DeviceContainer
from pyvesync.devices.vesyncpurifier import VeSyncAirEleva, VeSyncAirSprout

from homeassistant.components.sensor import (
    DOMAIN as SENSOR_DOMAIN,
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import (
    EntityCategory,
    UnitOfDensity,
    UnitOfElectricPotential,
    UnitOfEnergy,
    UnitOfPower,
    UnitOfRatio,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.typing import StateType, Undefined
from homeassistant.util import dt as dt_util
from homeassistant.util.variance import ignore_variance

from .common import (
    device_id,
    is_air_fryer,
    is_humidifier,
    is_outlet,
    is_pedestal_fan,
    rgetattr,
)
from .const import AIR_FRYER_MODE_MAP, VS_DISCOVERY
from .coordinator import VesyncConfigEntry, VeSyncDataCoordinator
from .entity import VeSyncBaseEntity

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0


@dataclass(frozen=True, kw_only=True)
class VeSyncSensorEntityDescription(SensorEntityDescription):
    """Describe VeSync sensor entity."""

    # Use the pyvesync attribute as the key unless backward compatibility
    # requires a different key to preserve existing entity unique IDs.
    state_attribute_name: str | None = None
    wait_for_reading: Callable[[VeSyncBaseDevice[Any]], bool] = lambda _: False
    exists_fn: Callable[[VeSyncBaseDevice[Any]], bool]

    value_fn: Callable[[VeSyncBaseDevice[Any]], StateType] | None = None
    state_value_fn: Callable[[FryerState], StateType] | None = None
    use_device_temperature_unit: bool = False
    # The state value is a remaining time in seconds, shown as the time it ends.
    end_time_from_remaining: bool = False
    # How far the end time may move before it is updated; defaults to the
    # device's time unit.
    end_time_variance: timedelta | None = None

    @property
    def source_attribute(self) -> str:
        """Return the pyvesync state attribute for this sensor."""
        return self.state_attribute_name or self.key.replace("-", "_")


@dataclass(frozen=True, kw_only=True)
class VeSyncMeasurementDescription(VeSyncSensorEntityDescription):
    """Discover optional measurements when the first reading arrives."""

    exists_fn: Callable[[VeSyncBaseDevice[Any]], bool] = lambda _: True
    wait_for_reading: Callable[[VeSyncBaseDevice[Any]], bool] = lambda _: True
    state_class: SensorStateClass | None = SensorStateClass.MEASUREMENT


def _supports_aqi(device: VeSyncBaseDevice[Any]) -> bool:
    """Return whether pyvesync stores an AQI in aq_percent for this model."""
    return isinstance(device, (VeSyncAirEleva, VeSyncAirSprout))


def _get_cook_status(state: FryerState) -> str | None:
    """Return the normalized cook status if available."""
    if state.cook_status is None:
        return None

    cook_status = state.cook_status.lower()
    return AIR_FRYER_MODE_MAP.get(cook_status, cook_status)


ACTIVE_BASKETS = {
    AirFryerChamber.CHAMBER_1: "basket_1",
    AirFryerChamber.CHAMBER_2: "basket_2",
    AirFryerChamber.WHOLE: "grandzone",
    AirFryerChamber.BOTH: "both",
}


def _get_active_basket(device: VeSyncBaseDevice[Any]) -> str | None:
    """Return the basket in use, None when idle."""
    if not is_air_fryer(device) or device.work_chamber is None:
        return None
    return ACTIVE_BASKETS[device.work_chamber]


def _get_cook_time_remaining(state: FryerState) -> int | None:
    """Return the seconds until the cook finishes, while they count down.

    None when paused or stopped, and in a Sync hold that is not counting down
    yet (no last timestamp), as the end time keeps moving then.
    """
    if state.cook_status not in RUNNING_STATUSES or state.last_timestamp is None:
        return None
    return state.total_time_remaining


def _end_time(remaining: int) -> datetime:
    """Return the time a remaining time in seconds ends."""
    return dt_util.utcnow() + timedelta(seconds=remaining)


# Variance of the end time ignored between updates: the poll time jitters, and
# a fryer reporting minutes steps a whole minute when polled near its boundary.
END_TIME_VARIANCE_SECONDS = timedelta(seconds=5)
END_TIME_VARIANCE_MINUTES = timedelta(seconds=90)
# The cloud only lowers the drying countdown every few minutes.
DRYING_END_TIME_VARIANCE = timedelta(minutes=5)


def _filter_life(key: str) -> VeSyncMeasurementDescription:
    """Describe a filter life percentage."""
    return VeSyncMeasurementDescription(
        key=key,
        translation_key=key.replace("-", "_"),
        native_unit_of_measurement=UnitOfRatio.PERCENTAGE,
        entity_category=EntityCategory.DIAGNOSTIC,
    )


def _pm_air_sensor(device_class: SensorDeviceClass) -> VeSyncMeasurementDescription:
    """Describe a particulate matter concentration."""
    return VeSyncMeasurementDescription(
        key=device_class.value,
        device_class=device_class,
        native_unit_of_measurement=UnitOfDensity.MICROGRAMS_PER_CUBIC_METER,
    )


def _outlet_energy_history(
    period: Literal["week", "month", "year"],
) -> VeSyncSensorEntityDescription:
    """Describe a plug's energy use over a reporting period."""
    return VeSyncSensorEntityDescription(
        key=f"energy-{period}ly",
        state_attribute_name=f"{period}ly_history.totalEnergy",
        translation_key=f"energy_{period}",
        device_class=SensorDeviceClass.ENERGY,
        native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        exists_fn=is_outlet,
        # Weekly and monthly totals can fall without a reset on plugs with rolling
        # windows, so neither has a state class.
        state_class=SensorStateClass.TOTAL_INCREASING if period == "year" else None,
    )


def _fryer_temperature(
    key: str, state_value_fn: Callable[[FryerState], StateType]
) -> VeSyncSensorEntityDescription:
    """Describe a fryer chamber temperature in the device's unit."""
    return VeSyncSensorEntityDescription(
        key=key,
        translation_key=key,
        device_class=SensorDeviceClass.TEMPERATURE,
        use_device_temperature_unit=True,
        state_class=SensorStateClass.MEASUREMENT,
        exists_fn=is_air_fryer,
        state_value_fn=state_value_fn,
    )


SENSOR_DESCRIPTIONS = (
    # Filter life (purifiers and humidifiers) and purifier AQI
    _filter_life("filter-life"),
    VeSyncMeasurementDescription(
        key="aqi",
        state_attribute_name="aq_percent",
        device_class=SensorDeviceClass.AQI,
        exists_fn=_supports_aqi,
    ),
    # Additional purifier filters and replacement timing
    _filter_life("carbon-filter-life"),
    _filter_life("pre-filter-life"),
    VeSyncMeasurementDescription(
        key="filter-remaining-days",
        state_attribute_name="filter_remain_day",
        translation_key="filter_remaining_days",
        device_class=SensorDeviceClass.DURATION,
        native_unit_of_measurement=UnitOfTime.DAYS,
        entity_category=EntityCategory.DIAGNOSTIC,
    ),
    # Humidifier HEPA filter life
    _filter_life("hepa_filter_life"),
    # Air quality ratings and pollutant readings
    VeSyncMeasurementDescription(
        key="air-quality",
        state_attribute_name="air_quality_string",
        translation_key="air_quality",
        state_class=None,
        device_class=SensorDeviceClass.ENUM,
        options=["excellent", "good", "moderate", "poor"],
    ),
    _pm_air_sensor(SensorDeviceClass.PM1),
    _pm_air_sensor(SensorDeviceClass.PM10),
    _pm_air_sensor(SensorDeviceClass.PM25),
    VeSyncMeasurementDescription(
        key="co2",
        device_class=SensorDeviceClass.CO2,
        native_unit_of_measurement=UnitOfRatio.PARTS_PER_MILLION,
    ),
    VeSyncMeasurementDescription(
        key="voc",
        translation_key="voc",
    ),
    # Humidity and temperature
    VeSyncMeasurementDescription(
        key="humidity",
        device_class=SensorDeviceClass.HUMIDITY,
        native_unit_of_measurement=UnitOfRatio.PERCENTAGE,
        # Humidifiers always support humidity, even before the first reading.
        wait_for_reading=lambda device: not is_humidifier(device),
    ),
    VeSyncMeasurementDescription(
        key="temperature",
        device_class=SensorDeviceClass.TEMPERATURE,
        native_unit_of_measurement=UnitOfTemperature.FAHRENHEIT,
        # pyvesync scales only pedestal fan readings to °F; tower fan scale is unconfirmed.
        exists_fn=lambda device: is_humidifier(device) or is_pedestal_fan(device),
    ),
    VeSyncSensorEntityDescription(
        key="power",
        translation_key="current_power",
        device_class=SensorDeviceClass.POWER,
        native_unit_of_measurement=UnitOfPower.WATT,
        state_class=SensorStateClass.MEASUREMENT,
        exists_fn=is_outlet,
    ),
    VeSyncSensorEntityDescription(
        key="energy",
        device_class=SensorDeviceClass.ENERGY,
        native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        exists_fn=is_outlet,
        translation_key="energy_today",
        state_class=SensorStateClass.TOTAL_INCREASING,
    ),
    _outlet_energy_history("week"),
    _outlet_energy_history("month"),
    _outlet_energy_history("year"),
    VeSyncSensorEntityDescription(
        key="voltage",
        translation_key="current_voltage",
        device_class=SensorDeviceClass.VOLTAGE,
        native_unit_of_measurement=UnitOfElectricPotential.VOLT,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        exists_fn=is_outlet,
    ),
    VeSyncSensorEntityDescription(
        key="drying_end_time",
        translation_key="drying_end_time",
        device_class=SensorDeviceClass.TIMESTAMP,
        value_fn=lambda device: (
            device.state.drying_mode_time_remain
            if device.state.drying_mode_status == DryingModes.RUNNING
            else None
        ),
        end_time_from_remaining=True,
        end_time_variance=DRYING_END_TIME_VARIANCE,
        exists_fn=lambda device: (
            is_humidifier(device) and HumidifierFeatures.DRYING_MODE in device.features
        ),
    ),
    VeSyncSensorEntityDescription(
        key="cook_status",
        translation_key="cook_status",
        device_class=SensorDeviceClass.ENUM,
        state_value_fn=_get_cook_status,
        exists_fn=is_air_fryer,
        options=[
            "cooking_end",
            "cooking",
            "cooking_stop",
            "heating",
            "ready",
            "appointing",
            "hold",
            "preheat_end",
            "preheat_stop",
            "pull_out",
            "standby",
        ],
    ),
    VeSyncSensorEntityDescription(
        key="active_basket",
        translation_key="active_basket",
        device_class=SensorDeviceClass.ENUM,
        value_fn=_get_active_basket,
        exists_fn=lambda device: is_air_fryer(device) and device.is_dual_chamber,
        options=list(ACTIVE_BASKETS.values()),
    ),
    _fryer_temperature("current_temp", lambda state: state.current_temp),
    _fryer_temperature("cook_set_temp", lambda state: state.cook_set_temp),
    VeSyncSensorEntityDescription(
        key="cook_set_time",
        translation_key="cook_set_time",
        device_class=SensorDeviceClass.DURATION,
        native_unit_of_measurement=UnitOfTime.SECONDS,
        state_value_fn=lambda state: state.cook_set_time,
        exists_fn=is_air_fryer,
    ),
    VeSyncSensorEntityDescription(
        key="cook_end_time",
        translation_key="cook_end_time",
        device_class=SensorDeviceClass.TIMESTAMP,
        state_value_fn=_get_cook_time_remaining,
        end_time_from_remaining=True,
        exists_fn=is_air_fryer,
    ),
    VeSyncSensorEntityDescription(
        key="preheat_set_time",
        translation_key="preheat_set_time",
        device_class=SensorDeviceClass.DURATION,
        native_unit_of_measurement=UnitOfTime.SECONDS,
        state_value_fn=lambda state: state.preheat_set_time,
        exists_fn=lambda device: (
            is_air_fryer(device) and AirFryerFeatures.PREHEAT in device.features
        ),
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: VesyncConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up VeSync sensors."""
    coordinator = config_entry.runtime_data
    type Candidate = tuple[VeSyncBaseDevice[Any], VeSyncSensorEntityDescription]
    pending: list[Candidate] = []
    unsubscribe: Callable[[], None] | None = None

    @callback
    def stop_listening() -> None:
        """Stop checking for optional readings."""
        nonlocal unsubscribe
        if unsubscribe is not None:
            unsubscribe()
            unsubscribe = None

    @callback
    def add_sensors(candidates: Iterable[Candidate], *, refresh: bool) -> None:
        """Add sensors and keep only supported readings still missing."""
        nonlocal unsubscribe
        registered = set()
        if not refresh:
            registered = {
                entry.unique_id
                for entry in er.async_entries_for_config_entry(
                    er.async_get(hass), config_entry.entry_id
                )
                if entry.domain == SENSOR_DOMAIN
            }
        entities: list[VeSyncSensorEntity] = []
        for device, description in candidates:
            if not description.exists_fn(device):
                continue
            if (
                description.wait_for_reading(device)
                and f"{device_id(device)}-{description.key}" not in registered
            ):
                reading = getattr(
                    device.state,
                    description.source_attribute,
                    Undefined,
                )
                if reading is Undefined:
                    continue
                if reading is None:
                    pending.append((device, description))
                    continue
            chambers: tuple[int | None, ...] = (None,)
            if description.state_value_fn is not None and is_air_fryer(device):
                chambers = (1, 2) if device.is_dual_chamber else (1,)
            entities.extend(
                VeSyncSensorEntity(device, description, coordinator, chamber=chamber)
                for chamber in chambers
            )

        if entities:
            async_add_entities(entities, update_before_add=not refresh)
        if not pending:
            stop_listening()
        elif unsubscribe is None:
            unsubscribe = coordinator.async_add_listener(check_readings)

    @callback
    def check_readings() -> None:
        """Retry only devices already discovered, even if a CID was reused."""
        nonlocal pending
        current = {id(device) for device in coordinator.manager.devices}
        waiting, pending = pending, []
        add_sensors((pair for pair in waiting if id(pair[0]) in current), refresh=True)

    @callback
    def discover(devices: DeviceContainer | list[VeSyncBaseDevice[Any]]) -> None:
        """Discover sensors for new devices."""
        add_sensors(
            (
                (device, description)
                for device in devices
                for description in SENSOR_DESCRIPTIONS
            ),
            refresh=False,
        )

    config_entry.async_on_unload(
        async_dispatcher_connect(
            hass, VS_DISCOVERY.format(config_entry.entry_id), discover
        )
    )
    config_entry.async_on_unload(stop_listening)
    discover(coordinator.manager.devices)


class VeSyncSensorEntity(VeSyncBaseEntity[VeSyncBaseDevice[Any]], SensorEntity):
    """Representation of a sensor describing a VeSync device."""

    entity_description: VeSyncSensorEntityDescription

    def __init__(
        self,
        device: VeSyncBaseDevice[Any],
        description: VeSyncSensorEntityDescription,
        coordinator: VeSyncDataCoordinator,
        chamber: int | None = None,
    ) -> None:
        """Initialize the VeSync outlet device."""
        super().__init__(device, coordinator)
        self.entity_description = description
        self._attr_unique_id = f"{super().unique_id}-{description.key}"
        self._fryer_state: FryerState | None = None
        if chamber is not None and is_air_fryer(device):
            self._fryer_state = (
                device.state_chamber_2 if chamber == 2 else device.state_chamber_1
            )
            if device.is_dual_chamber:
                self._attr_translation_key = f"{description.translation_key}_basket"
                self._attr_translation_placeholders = {"basket": str(chamber)}
            if chamber == 2:
                self._attr_unique_id += "-chamber_2"
        self._end_time_variance: timedelta | None = None
        self._get_end_time: Callable[[int], datetime] | None = None
        if description.end_time_from_remaining:
            self._end_time_variance = description.end_time_variance or (
                END_TIME_VARIANCE_SECONDS
                if rgetattr(device, "time_units") == TimeUnits.SECONDS
                else END_TIME_VARIANCE_MINUTES
            )

    @property
    @override
    def native_value(self) -> StateType | datetime:
        """Return the state of the sensor."""
        value: StateType
        if self.entity_description.state_value_fn is not None:
            if self._fryer_state is None:
                return None
            value = self.entity_description.state_value_fn(self._fryer_state)
        elif self.entity_description.value_fn is not None:
            value = self.entity_description.value_fn(self.device)
        else:
            attribute = self.entity_description.source_attribute
            value = (
                cast(StateType, rgetattr(self.device.state, attribute))
                if "." in attribute
                else getattr(self.device.state, attribute, None)
            )
            # HA rejects unlisted enum states like pyvesync's "unknown".
            options = self.entity_description.options
            if options is not None and value not in options:
                return None
            return value
        if self._end_time_variance is None:
            return value
        if value is None:
            # Paused, stopped or done: the next run starts from a fresh end time.
            self._get_end_time = None
            return None
        if self._get_end_time is None:
            self._get_end_time = ignore_variance(_end_time, self._end_time_variance)
        return self._get_end_time(int(value))

    @property
    @override
    def native_unit_of_measurement(self) -> str | None:
        """Return the unit the value was reported in by the sensor."""
        if self.entity_description.use_device_temperature_unit and is_air_fryer(
            self.device
        ):
            if self.device.temp_unit == TemperatureUnits.CELSIUS:
                return UnitOfTemperature.CELSIUS
            if self.device.temp_unit == TemperatureUnits.FAHRENHEIT:
                return UnitOfTemperature.FAHRENHEIT
        return super().native_unit_of_measurement
