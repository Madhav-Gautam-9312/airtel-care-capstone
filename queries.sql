-- name: churn_by_contract
SELECT
    contract,
    COUNT(*) AS total_subscribers,
    SUM(churned) AS churned_subscribers,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(monthly_charges_inr), 2) AS avg_monthly_charges_inr
FROM subscribers
GROUP BY contract
ORDER BY churn_rate_pct DESC;

-- name: churn_and_revenue_by_plan
SELECT
    p.plan_id,
    p.plan_name,
    p.line,
    p.monthly_price_inr,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(100.0 * AVG(s.churned), 2) AS churn_rate_pct,
    ROUND(SUM(COALESCE(s.total_billed_inr, 0)), 2) AS total_billed_inr
FROM plans p
LEFT JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name, p.line, p.monthly_price_inr
ORDER BY p.plan_id;

-- name: ticket_sla_by_category_channel
SELECT
    category,
    channel,
    COUNT(*) AS tickets,
    ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
    SUM(CASE WHEN priority = 'High' THEN 1 ELSE 0 END) AS high_priority_tickets
FROM tickets
GROUP BY category, channel
ORDER BY avg_resolution_hours DESC;

-- name: usage_trend_churn_vs_retained
WITH monthly_avg AS (
    SELECT
        s.churned,
        u.month,
        ROUND(AVG(u.data_gb), 2) AS avg_data_gb
    FROM monthly_usage u
    JOIN subscribers s ON s.subscriber_id = u.subscriber_id
    GROUP BY s.churned, u.month
)
SELECT
    churned,
    month,
    avg_data_gb,
    ROUND(
        avg_data_gb - LAG(avg_data_gb) OVER (PARTITION BY churned ORDER BY month),
        2
    ) AS mom_delta_gb
FROM monthly_avg
ORDER BY churned, month;

-- name: agent_handle_time_delta
SELECT
    agent_id,
    agent_name,
    city,
    hours_before,
    hours_after,
    ROUND(hours_after - hours_before, 2) AS delta_hours
FROM agents
ORDER BY delta_hours ASC, agent_id;
