-- PathTrack extract: one day of ndt7 download tests, with the first 3 s of
-- server-side measurements plus each test's final BytesAcked and ElapsedTime.
--
-- Run ONLY through `make extract` (src/pathtrack/extract.py), which:
--   * runs in the measurement-lab project (--project_id=measurement-lab),
--   * dry-runs first and stops over --max-gb, then sets --maximum_bytes_billed,
--   * writes the result to data/raw/<day>.json, never to a BigQuery table.
--
-- Parameters:
--   @day      DATE   the partition to read (one day per run)
--   @per_day  INT64  tests kept per day after the filters (default 4000)
--
-- Cost notes:
--   * BigQuery bills by the leaf columns referenced, not by rows returned. LIMIT
--     doesn't lower bytes scanned; the column list and the date filter do.
--   * Every column below is a leaf. Never reference `raw`, `raw.Download` or a
--     whole ServerMeasurements element: that scans every nested column.
--   * `date = @day` prunes to one partition (a query parameter is a constant).
--
-- Filters (product-spec.md §3.4):
--   * download tests only: a test with no raw.Download measurements has no final
--     ElapsedTime, and `final_elapsed_us IS NOT NULL` drops it;
--   * keep full-length tests (final ElapsedTime 9–15.5 s) and early exits (final
--     BytesAcked >= 240 MB); drop other short tests;
--   * drop zero or missing a.MeanThroughputMbps (a 0 there means "missing").
--
-- Units are M-Lab's, unchanged: TCPInfo times and RTTs in µs, a.MinRTT in ms,
-- BBRInfo.BW and DeliveryRate in bytes/s. src/pathtrack/data.py converts them.

WITH tests AS (
  SELECT
    id,
    date,
    a.MeanThroughputMbps AS mean_throughput_mbps,
    a.MinRTT AS a_min_rtt_ms,
    a.LossRate AS a_loss_rate,
    client.Network.ASNumber AS asn,
    client.Geo.CountryCode AS country,
    (
      SELECT COUNT(m.TCPInfo.ElapsedTime)
      FROM UNNEST(raw.Download.ServerMeasurements) AS m
    ) AS n_meas,
    (
      SELECT AS STRUCT
        m.TCPInfo.ElapsedTime AS elapsed_us,
        m.TCPInfo.BytesAcked AS bytes_acked
      FROM UNNEST(raw.Download.ServerMeasurements) AS m
      WHERE m.TCPInfo.ElapsedTime IS NOT NULL
      ORDER BY m.TCPInfo.ElapsedTime DESC
      LIMIT 1
    ) AS final,
    ARRAY(
      SELECT AS STRUCT
        m.TCPInfo.ElapsedTime AS t_us,
        m.TCPInfo.BytesAcked AS bytes_acked,
        m.TCPInfo.RTT AS rtt_us,
        m.TCPInfo.RTTVar AS rttvar_us,
        m.TCPInfo.MinRTT AS minrtt_us,
        m.TCPInfo.SndCwnd AS snd_cwnd,
        m.TCPInfo.CAState AS ca_state,
        m.TCPInfo.TotalRetrans AS total_retrans,
        m.TCPInfo.BytesRetrans AS bytes_retrans,
        m.TCPInfo.RWndLimited AS rwnd_limited_us,
        m.TCPInfo.SndBufLimited AS sndbuf_limited_us,
        m.TCPInfo.BusyTime AS busy_time_us,
        m.TCPInfo.DeliveryRate AS delivery_rate_Bps,
        m.BBRInfo.BW AS bbr_bw_Bps,
        m.BBRInfo.MinRTT AS bbr_minrtt_us
      FROM UNNEST(raw.Download.ServerMeasurements) AS m
      WHERE m.TCPInfo.ElapsedTime <= 3000000
      ORDER BY m.TCPInfo.ElapsedTime
    ) AS first3s
  FROM `measurement-lab.ndt.ndt7`
  WHERE date = @day
)

SELECT
  id,
  date,
  mean_throughput_mbps,
  a_min_rtt_ms,
  a_loss_rate,
  asn,
  country,
  n_meas,
  final.elapsed_us AS final_elapsed_us,
  final.bytes_acked AS final_bytes_acked,
  first3s
FROM tests
WHERE mean_throughput_mbps > 0
  AND final.elapsed_us IS NOT NULL
  AND (
    final.elapsed_us BETWEEN 9000000 AND 15500000
    OR final.bytes_acked >= 240000000
  )
-- Deterministic hash sample; `id` breaks (unlikely) fingerprint ties.
ORDER BY FARM_FINGERPRINT(id), id
LIMIT @per_day
