SELECT pickup_borough, dropoff_borough, COUNT(*) AS trip_count,
       ROUND(AVG(duration_min), 2) AS avg_trip_min,
       ROUND(100.0 * AVG(CASE WHEN duration_min >= 30 THEN 1.0 ELSE 0.0 END), 2) AS pct_over_30_min
FROM trips
GROUP BY pickup_borough, dropoff_borough
HAVING COUNT(*) >= 40
ORDER BY pct_over_30_min DESC, trip_count DESC;

SELECT pickup_hour, COUNT(*) AS trip_count, ROUND(AVG(duration_min), 2) AS avg_trip_min,
       ROUND(100.0 * AVG(CASE WHEN duration_min >= 30 THEN 1.0 ELSE 0.0 END), 2) AS pct_over_30_min
FROM trips
GROUP BY pickup_hour
ORDER BY pickup_hour;
