// ── KPIs ───────────────────────────────────────────────────────
async function loadKPIs() {
  const d = await api('/api/kpis');
  const grid = document.getElementById('kpi-grid');
  if (!grid) return;
  if (!d) {
    grid.innerHTML = '<div class="kpi-card" style="grid-column:1/-1;text-align:center;color:#6b7280">Failed to load KPIs. Please refresh.</div>';
    return;
  }

  grid.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-icon" style="background:#eff6ff">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2"><path d="M17 21v-2a4 4 0 00-4-4H5a4 4 0 00-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 00-3-3.87"/><path d="M16 3.13a4 4 0 010 7.75"/></svg>
      </div>
      <div class="kpi-label">Total Customers</div>
      <div class="kpi-value">${Number(d.total).toLocaleString()}</div>
      <div class="kpi-sub">Active portfolio</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-icon" style="background:#fef2f2">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>
      </div>
      <div class="kpi-label">Churned Customers</div>
      <div class="kpi-value">${Number(d.churned).toLocaleString()}</div>
      <div class="kpi-sub up">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="18 15 12 9 6 15"/></svg>
        ${d.churn_rate}% churn rate
      </div>
    </div>
    <div class="kpi-card">
      <div class="kpi-icon" style="background:#fff7ed">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#f97316" stroke-width="2"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 000 7h5a3.5 3.5 0 010 7H6"/></svg>
      </div>
      <div class="kpi-label">Revenue at Risk</div>
      <div class="kpi-value">৳${(d.revenue_at_risk / 1000000).toFixed(1)}M</div>
      <div class="kpi-sub up">High & Critical accounts</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-icon" style="background:#fef2f2">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
      </div>
      <div class="kpi-label">Critical Risk Customers</div>
      <div class="kpi-value">${Number(d.critical).toLocaleString()}</div>
      <div class="kpi-sub up">Needs immediate action</div>
    </div>
  `;
}

// ── Predict result ─────────────────────────────────────────────
function showResult(d) {
  const panel = document.getElementById('predict-result');
  panel.style.display = 'block';

  const clr = { Critical: '#dc2626', High: '#f97316', Medium: '#a16207', Low: '#16a34a' };
  const bg  = { Critical: '#fef2f2', High: '#fff7ed', Medium: '#fefce8', Low: '#f0fdf4' };

  document.getElementById('result-prob').textContent  = d.probability + '%';
  document.getElementById('result-prob').style.color  = clr[d.risk_level] || '#111';

  const badge = document.getElementById('result-badge');
  badge.textContent          = d.risk_level + ' Risk';
  badge.style.background     = bg[d.risk_level] || '#f1f5f9';
  badge.style.color          = clr[d.risk_level] || '#111';
  badge.style.border         = `1.5px solid ${clr[d.risk_level] || '#e5e9f0'}`;

  renderGauge(d.probability, d.risk_level);

  document.getElementById('recs-list').innerHTML = d.recommendations.map(r => `
    <div class="rec-item ${r.level}">
      <span>${r.text}</span>
    </div>
  `).join('');

  panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
}
