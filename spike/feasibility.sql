-- PathTrack feasibility pull: 1,000 ndt7 download tests with their first 3 s of
-- server-side measurements. Run ONLY via scripts/feasibility.sh (dry run + byte cap).
--
-- Cost notes:
--   * BigQuery bills by the leaf columns referenced, not rows returned. LIMIT does
--     not reduce bytes scanned; the date filter and the column list do.
--   * Every field below is a leaf column. Never SELECT raw, raw.Download or a whole
--     ServerMeasurements struct: that scans every nested column.
--   * The date filter must stay a literal so partition pruning applies.
SELECT
  id,
  a.MeanThroughputMbps,
  a.MinRTT,
  a.LossRate,
  client.Network.ASNumber AS asn,
  client.Geo.CountryCode AS country,
  ARRAY_LENGTH(raw.Download.ServerMeasurements) AS n_meas,
  (SELECT MAX(m.TCPInfo.ElapsedTime) FROM UNNEST(raw.Download.ServerMeasurements) AS m) AS dur_us,
  ARRAY(
    SELECT AS STRUCT
      m.TCPInfo.ElapsedTime AS t_us,
      m.TCPInfo.BytesAcked AS bytes_acked,
      m.TCPInfo.RTT AS rtt_us,
      m.TCPInfo.RTTVar AS rttvar_us,
      m.TCPInfo.MinRTT AS minrtt_us,
      m.TCPInfo.SndCwnd AS cwnd,
      m.TCPInfo.TotalRetrans AS total_retrans,
      m.TCPInfo.BytesRetrans AS bytes_retrans,
      m.TCPInfo.CAState AS ca_state,
      m.TCPInfo.RWndLimited AS rwnd_limited_us,
      m.TCPInfo.SndBufLimited AS sndbuf_limited_us,
      m.BBRInfo.BW AS bbr_bw_Bps,
      m.BBRInfo.MinRTT AS bbr_minrtt_us
    FROM UNNEST(raw.Download.ServerMeasurements) AS m
    WHERE m.TCPInfo.ElapsedTime <= 3000000
    ORDER BY t_us
  ) AS first3s
FROM `measurement-lab.ndt.ndt7`
WHERE date = '2025-06-01'
  AND raw.Download IS NOT NULL
LIMIT 1000
