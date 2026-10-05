-- Domain model. Names follow the blueprint's persistence model; additions are marked (+).

CREATE TABLE tariffs (id uuid PRIMARY KEY, utility text NOT NULL, timezone text NOT NULL, rate_json jsonb NOT NULL);

CREATE TABLE buildings (
  id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, name text NOT NULL, timezone text NOT NULL, floor_area_sqft numeric NOT NULL, tariff_id uuid REFERENCES tariffs,
  model_params jsonb NOT NULL,                                  -- (+) thermal / plant parameters the optimizer and simulator share
  UNIQUE (tenant_id, name));
SELECT enable_tenant_rls('buildings');

CREATE TABLE equipment (id uuid PRIMARY KEY, building_id uuid NOT NULL REFERENCES buildings, equipment_type text NOT NULL, external_id text NOT NULL, rated_capacity numeric, metadata jsonb NOT NULL);
CREATE INDEX equipment_building ON equipment (building_id);
CREATE TABLE sensors (id uuid PRIMARY KEY, equipment_id uuid NOT NULL REFERENCES equipment, metric text NOT NULL, unit text NOT NULL, sample_interval_sec int NOT NULL,
  min_valid numeric NOT NULL, max_valid numeric NOT NULL);
CREATE INDEX sensors_equipment ON sensors (equipment_id);

-- Raw readings. The primary key makes re-sent batches harmless.
CREATE TABLE telemetry (sensor_id uuid REFERENCES sensors, ts timestamptz, value double precision, quality text NOT NULL, PRIMARY KEY (sensor_id, ts));

CREATE TABLE building_hourly (                                  -- (+) hourly roll-up the models read (the telemetry-service down-sample)
  building_id uuid REFERENCES buildings, ts timestamptz, meter_kw real, oat_c real, occupancy real, cooling_kw real, chiller_kw real, heating_kw real,
  zone_c real, return_c real, mixed_c real, damper_cmd real, zone_true_c real, PRIMARY KEY (building_id, ts));

CREATE TABLE weather (building_id uuid REFERENCES buildings, ts timestamptz, oat_c real NOT NULL, oat_forecast_c real NOT NULL, PRIMARY KEY (building_id, ts));     -- (+)
CREATE TABLE sim_state (building_id uuid PRIMARY KEY REFERENCES buildings, ts timestamptz NOT NULL, state jsonb NOT NULL);                                        -- (+) the simulated plant

CREATE TABLE forecasts (id uuid PRIMARY KEY, building_id uuid NOT NULL REFERENCES buildings, forecast_type text NOT NULL, generated_at timestamptz NOT NULL,
  horizon_start timestamptz NOT NULL, horizon_end timestamptz NOT NULL, "values" jsonb NOT NULL, metrics jsonb NOT NULL);

CREATE TABLE faults (id uuid PRIMARY KEY, equipment_id uuid NOT NULL REFERENCES equipment, fault_type text NOT NULL, opened_at timestamptz NOT NULL, severity text NOT NULL,
  estimated_cost_per_day numeric NOT NULL, evidence jsonb NOT NULL, status text NOT NULL,
  last_seen_at timestamptz NOT NULL, detector_version text NOT NULL,                                               -- (+)
  UNIQUE (equipment_id, fault_type, opened_at));

CREATE TABLE control_actions (id uuid PRIMARY KEY, building_id uuid NOT NULL REFERENCES buildings, equipment_id uuid NOT NULL REFERENCES equipment, action_type text NOT NULL,
  requested_value numeric, requested_at timestamptz NOT NULL, safety_check text NOT NULL, executed_at timestamptz, outcome jsonb NOT NULL,
  approved_by uuid, approved_at timestamptz, status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','executed','rejected')));          -- (+)
CREATE INDEX control_actions_building ON control_actions (building_id, requested_at DESC);

CREATE TABLE comfort_zones (id uuid PRIMARY KEY, building_id uuid NOT NULL REFERENCES buildings, zone_name text NOT NULL, occupied_temp_min numeric NOT NULL,
  occupied_temp_max numeric NOT NULL, schedule jsonb NOT NULL);

CREATE TABLE savings_periods (id uuid PRIMARY KEY, building_id uuid NOT NULL REFERENCES buildings, start_at timestamptz NOT NULL, end_at timestamptz NOT NULL,
  baseline_kwh numeric NOT NULL, actual_kwh numeric NOT NULL, normalized_savings_kwh numeric NOT NULL,
  detail jsonb NOT NULL);                                                                                          -- (+)
