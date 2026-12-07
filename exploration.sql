-- Used Car Price Predictor — SQL exploration
-- Run against a SQLite database holding the cleaned data in a
-- table called `cars` (columns: price, brand, brand_top, model,
-- year, age, mileage, title_status, salvage).
--
--     sqlite3 cars.db
--     sqlite> .read exploration.sql
--
-- Or load it from Python (see used_car_price_predictor.py).
-- SQLite has no MEDIAN() function, so these queries report
-- average price by group. The exact medians quoted in the README
-- are the pandas medians computed by the Python script; they show
-- the same pattern (price falls with mileage and age).

-- 1. How does price change as mileage rises?
SELECT
    CASE
        WHEN mileage <= 25000 THEN '0-25k miles'
        WHEN mileage <= 50000 THEN '25k-50k miles'
        WHEN mileage <= 100000 THEN '50k-100k miles'
        WHEN mileage <= 200000 THEN '100k-200k miles'
        ELSE '200k-500k miles'
    END AS mileage_band,
    COUNT(*) AS n,
    CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
FROM cars
GROUP BY mileage_band
ORDER BY MIN(mileage);

-- 2. How does price change as cars get older?
SELECT
    CASE
        WHEN age <= 2 THEN '0-2 years old'
        WHEN age <= 5 THEN '3-5 years old'
        WHEN age <= 10 THEN '6-10 years old'
        WHEN age <= 20 THEN '11-20 years old'
        ELSE '21-30 years old'
    END AS age_band,
    COUNT(*) AS n,
    CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
FROM cars
GROUP BY age_band
ORDER BY MIN(age);

-- 3. Which brands hold value best? (median price by brand is in
--    the README; this query gives the average, brands with 10+
--    listings only, so a brand with 1-2 cars cannot dominate.)
SELECT
    brand,
    COUNT(*) AS n,
    CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
FROM cars
GROUP BY brand
HAVING COUNT(*) >= 10
ORDER BY AVG(price) DESC;

-- 4. Clean title vs salvage title — how much is a salvage title worth?
SELECT
    title_status,
    COUNT(*) AS n,
    CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
FROM cars
GROUP BY title_status
ORDER BY AVG(price) DESC;
