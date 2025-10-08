-- hospital_voice_nearby.sql
-- Generated on 2025-10-08 12:19:18
-- PostgreSQL setup for Hospital Voice Nearby app

-- Step 1: Enable extensions
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS unaccent;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Step 2: Create hospitals table
CREATE TABLE IF NOT EXISTS hospitals (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    specialty TEXT,
    type TEXT DEFAULT 'hospital',
    insurances TEXT[],
    address TEXT,
    city TEXT,
    state TEXT,
    lat DOUBLE PRECISION NOT NULL,
    lon DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

-- Step 3: Add geography column and trigger
ALTER TABLE hospitals
ADD COLUMN IF NOT EXISTS geom GEOGRAPHY(Point, 4326);

UPDATE hospitals
SET geom = ST_SetSRID(ST_MakePoint(lon, lat), 4326);

CREATE OR REPLACE FUNCTION sync_geom()
RETURNS TRIGGER AS $$
BEGIN
  NEW.geom = ST_SetSRID(ST_MakePoint(NEW.lon, NEW.lat), 4326);
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_sync_geom ON hospitals;
CREATE TRIGGER trg_sync_geom
BEFORE INSERT OR UPDATE ON hospitals
FOR EACH ROW
EXECUTE FUNCTION sync_geom();

-- Step 4: Indexes
CREATE INDEX IF NOT EXISTS idx_hospitals_geom ON hospitals USING gist (geom);
CREATE INDEX IF NOT EXISTS idx_hospitals_specialty ON hospitals USING gin (to_tsvector('simple', specialty));
CREATE INDEX IF NOT EXISTS idx_hospitals_insurances ON hospitals USING gin (insurances);
CREATE INDEX IF NOT EXISTS idx_hospitals_city ON hospitals (city);

-- Step 5: Sample data
INSERT INTO hospitals (name, specialty, type, insurances, address, city, state, lat, lon) VALUES
('Jaipur Heart Care', 'cardiology', 'hospital', ARRAY['star health','hdfc ergo'], 'MI Road', 'Jaipur', 'Rajasthan', 26.9124, 75.7873),
('Sharma Eye Clinic', 'ophthalmology', 'clinic', ARRAY['icici lombard'], 'Malviya Nagar', 'Jaipur', 'Rajasthan', 26.8528, 75.8059),
('City ENT Center', 'ent', 'clinic', ARRAY['niva bupa','care health'], 'Vaishali Nagar', 'Jaipur', 'Rajasthan', 26.9110, 75.7406),
('Metro Hospital', 'neurology', 'hospital', ARRAY['icici lombard','niva bupa'], 'Tonk Road', 'Jaipur', 'Rajasthan', 26.8605, 75.7936),
('Apollo Multispeciality', 'orthopedics', 'hospital', ARRAY['star health','axa'], 'Sodala', 'Jaipur', 'Rajasthan', 26.9032, 75.7751),
('Dubai Care Center', 'cardiology', 'hospital', ARRAY['oman insurance','daman'], 'Sheikh Zayed Rd', 'Dubai', 'UAE', 25.2048, 55.2708),
('Aster Hospital', 'oncology', 'hospital', ARRAY['axa','metlife'], 'Mankhool', 'Dubai', 'UAE', 25.2500, 55.3000),
('Al Zahra Hospital', 'maternity', 'hospital', ARRAY['takaful emarat','oman insurance'], 'Al Barsha', 'Dubai', 'UAE', 25.1171, 55.2032),
('Delhi Care Neuro', 'neurology', 'hospital', ARRAY['sbi general','care health'], 'Dwarka', 'Delhi', 'Delhi', 28.5921, 77.0460),
('Fortis Delhi', 'cardiology', 'hospital', ARRAY['icici lombard','niva bupa'], 'Vasant Kunj', 'Delhi', 'Delhi', 28.5204, 77.1553);

-- Step 6: Distance query example
-- SELECT name, specialty, city, ST_DistanceSphere(geom, ST_MakePoint(75.8060, 26.9120)) AS meters
-- FROM hospitals
-- WHERE ST_DWithin(geom, ST_MakePoint(75.8060, 26.9120)::geography, 5000)
-- ORDER BY meters LIMIT 10;
