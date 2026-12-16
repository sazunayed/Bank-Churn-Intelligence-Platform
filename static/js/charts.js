// ── Plotly defaults ──────────────────────────────────────────
const PLOT_CONFIG = { responsive: true, displayModeBar: false };
const FONT = { family: 'Inter, system-ui, sans-serif', size: 12, color: '#4b5563' };
const BASE_LAYOUT = {
  paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
  font: FONT, margin: { t: 20, b: 40, l: 40, r: 20 },
  legend: { bgcolor: 'rgba(0,0,0,0)', borderwidth: 0 },
  xaxis: { gridcolor: '#e5e9f0', zerolinecolor: '#e5e9f0', linecolor: '#e5e9f0', tickfont: FONT },
  yaxis: { gridcolor: '#e5e9f0', zerolinecolor: '#e5e9f0', linecolor: '#e5e9f0', tickfont: FONT },
};

const RISK_CLR = { Critical: '#dc2626', High: '#f97316', Medium: '#eab308', Low: '#16a34a' };
const PALETTE  = ['#2563eb','#7c3aed','#db2777','#059669','#d97706','#0891b2'];

function layout(overrides = {}) {
  return Object.assign({}, BASE_LAYOUT, overrides);
}

// ── Dashboard Charts ─────────────────────────────────────────
async function loadDashboardCharts() {
  await Promise.all([
    fetchAndPlotSegmentChurn(),
    fetchAndPlotRiskDist(),
    fetchAndPlotTenure(),
    fetchAndPlotLocation(),
    fetchAndPlotComplaints(),
  ]);
}

async function fetchAndPlotSegmentChurn() {
  const data = await api('/api/charts/segment-churn');
  if (!data) return;
  Plotly.newPlot('chart-segment', [{
    type: 'bar', x: data.map(d => d.segment), y: data.map(d => d.churn_rate),
    text: data.map(d => d.churn_rate + '%'), textposition: 'outside',
    marker: { color: data.map(d => d.churn_rate), colorscale: [[0,'#bbf7d0'],[0.5,'#fde68a'],[1,'#fca5a5']], showscale: false },
    hovertemplate: '<b>%{x}</b><br>Churn Rate: %{y:.1f}%<extra></extra>',
  }], layout({ yaxis: { title: 'Churn Rate (%)', ...BASE_LAYOUT.yaxis } }), PLOT_CONFIG);
}

async function fetchAndPlotRiskDist() {
  const data = await api('/api/charts/risk-distribution');
  if (!data) return;
  Plotly.newPlot('chart-risk-dist', [{
    type: 'pie', labels: data.map(d => d.risk_level), values: data.map(d => d.count),
    hole: 0.5, marker: { colors: data.map(d => RISK_CLR[d.risk_level] || '#94a3b8') },
    textinfo: 'label+percent', textfont: { size: 12, family: 'Inter, sans-serif' },
    hovertemplate: '<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>',
  }], layout({ margin: { t: 20, b: 20, l: 20, r: 20 }, legend: { orientation: 'h', y: -0.1, ...BASE_LAYOUT.legend } }), PLOT_CONFIG);
}

async function fetchAndPlotTenure() {
  const data = await api('/api/charts/tenure-churn');
  if (!data) return;
  Plotly.newPlot('chart-tenure', [{
    type: 'scatter', mode: 'lines+markers',
    x: data.map(d => d.tenure_group), y: data.map(d => d.churn_rate),
    line: { color: '#2563eb', width: 3 },
    marker: { color: '#2563eb', size: 8, line: { color: '#fff', width: 2 } },
    fill: 'tozeroy', fillcolor: 'rgba(37,99,235,0.07)',
    hovertemplate: '<b>%{x}</b><br>Churn Rate: %{y:.1f}%<extra></extra>',
  }], layout({ yaxis: { title: 'Churn Rate (%)', ...BASE_LAYOUT.yaxis } }), PLOT_CONFIG);
}

async function fetchAndPlotLocation() {
  const data = await api('/api/charts/location-risk');
  if (!data) return;
  Plotly.newPlot('chart-location', [{
    type: 'bar', orientation: 'h',
    x: data.map(d => d.revenue), y: data.map(d => d.location),
    marker: { color: data.map(d => d.revenue), colorscale: [[0,'#fecdd3'],[1,'#dc2626']], showscale: false },
    text: data.map(d => '৳' + Number(d.revenue).toLocaleString()), textposition: 'outside',
    hovertemplate: '<b>%{y}</b><br>At-Risk Balance: ৳%{x:,.0f}<extra></extra>',
  }], layout({ margin: { t: 20, b: 20, l: 80, r: 60 }, xaxis: { title: 'Balance at Risk (BDT)', ...BASE_LAYOUT.xaxis } }), PLOT_CONFIG);
}

async function fetchAndPlotComplaints() {
  const data = await api('/api/charts/complaints-churn');
  if (!data) return;
  Plotly.newPlot('chart-complaints', [{
    type: 'bar', x: data.map(d => d.num_complaints), y: data.map(d => d.churn_rate),
    text: data.map(d => d.churn_rate + '%'), textposition: 'outside',
    marker: { color: data.map(d => d.churn_rate), colorscale: [[0,'#fef3c7'],[1,'#f97316']], showscale: false },
    hovertemplate: '<b>%{x} complaints</b><br>Churn Rate: %{y:.1f}%<extra></extra>',
  }], layout({ height: 260, xaxis: { title: 'Number of Complaints', ...BASE_LAYOUT.xaxis }, yaxis: { title: 'Churn Rate (%)', ...BASE_LAYOUT.yaxis } }), PLOT_CONFIG);
}

// ── Risk Explorer ─────────────────────────────────────────────
async function loadRiskTable(page = 1) {
  const levels   = getSelectedRiskLevels().join(',');
  if (!levels) {
    document.getElementById('risk-tbody').innerHTML = '<tr><td colspan="10" style="text-align:center;color:#94a3b8;padding:32px">Select at least one risk level</td></tr>';
    document.getElementById('rs-total').textContent = '0';
    document.getElementById('rs-prob').textContent = '—';
    document.getElementById('rs-balance').textContent = '৳0';
    document.getElementById('table-count').textContent = '0 customers';
    document.getElementById('pagination').innerHTML = '';
    return;
  }
  const minBal   = document.getElementById('balance-slider').value;
  const data     = await api(`/api/risk-customers?risk_levels=${encodeURIComponent(levels)}&min_balance=${minBal}&page=${page}&per_page=50`);
  if (!data) return;

  document.getElementById('rs-total').textContent   = Number(data.total).toLocaleString();
  document.getElementById('rs-prob').textContent     = data.avg_prob + '%';
  document.getElementById('rs-balance').textContent  = '৳' + Number(data.total_balance).toLocaleString();
  document.getElementById('table-count').textContent = `${Number(data.total).toLocaleString()} customers`;

  const tbody = document.getElementById('risk-tbody');
  tbody.innerHTML = data.rows.map(r => `
    <tr>
      <td style="font-weight:600;color:#111">${r.customer_id}</td>
      <td>${r.segment}</td>
      <td>${r.location}</td>
      <td>${r.age}</td>
      <td>${r.tenure_months}mo</td>
      <td>৳${Number(r.account_balance).toLocaleString()}</td>
      <td>${r.num_products}</td>
      <td>${r.num_complaints}</td>
      <td>
        <div class="prob-bar-wrap">
          <div class="prob-bar" style="width:${r.churn_probability}px;max-width:60px;background:${riskColor(r.risk_level)}"></div>
          <span>${r.churn_probability}%</span>
        </div>
      </td>
      <td><span class="risk-badge ${r.risk_level.toLowerCase()}">${r.risk_level}</span></td>
    </tr>
  `).join('');

  renderPagination(page, data.pages);
}

async function loadScatter() {
  const levels = getSelectedRiskLevels().join(',');
  if (!levels) return;
  const data   = await api(`/api/scatter/balance-risk?risk_levels=${encodeURIComponent(levels)}`);
  if (!data || data.length === 0) return;
  const groups = {};
  data.forEach(d => {
    if (!groups[d.risk_level]) groups[d.risk_level] = [];
    groups[d.risk_level].push(d);
  });
  const traces = Object.entries(groups).map(([lvl, pts]) => ({
    type: 'scatter', mode: 'markers', name: lvl,
    x: pts.map(p => p.account_balance), y: pts.map(p => p.churn_probability),
    marker: { color: RISK_CLR[lvl] || '#94a3b8', size: 7, opacity: 0.75, line: { color: '#fff', width: 1 } },
    text: pts.map(p => `${p.customer_id}<br>${p.segment}<br>Complaints: ${p.num_complaints}`),
    hovertemplate: '<b>%{text}</b><br>Balance: ৳%{x:,.0f}<br>Churn Prob: %{y:.1f}%<extra></extra>',
  }));
  Plotly.newPlot('chart-scatter', traces, layout({
    height: 380,
    xaxis: { title: 'Account Balance (BDT)', ...BASE_LAYOUT.xaxis },
    yaxis: { title: 'Churn Probability (%)', ...BASE_LAYOUT.yaxis },
    legend: { ...BASE_LAYOUT.legend, orientation: 'h', y: 1.05 },
  }), PLOT_CONFIG);
}

function getSelectedRiskLevels() {
  return [...document.querySelectorAll('.check-pill.active')].map(el => el.dataset.val);
}

function renderPagination(current, total) {
  const el = document.getElementById('pagination');
  if (!el) return;
  let html = '';
  const start = Math.max(1, current - 2);
  const end   = Math.min(total, current + 2);
  if (current > 1) html += `<button class="page-btn" onclick="gotoPage(${current-1})">‹</button>`;
  for (let i = start; i <= end; i++) {
    html += `<button class="page-btn ${i===current?'active':''}" onclick="gotoPage(${i})">${i}</button>`;
  }
  if (current < total) html += `<button class="page-btn" onclick="gotoPage(${current+1})">›</button>`;
  el.innerHTML = html;
}

function gotoPage(p) {
  loadRiskTable(p);
}

function riskColor(lvl) {
  return RISK_CLR[lvl] || '#94a3b8';
}

// ── Segment Charts ────────────────────────────────────────────
async function loadSegmentCharts() {
  await Promise.all([
    fetchAndPlotDigital(),
    fetchAndPlotProducts(),
    fetchAndPlotHeatmap(),
    fetchAndPlotCreditScore(),
  ]);
}

async function fetchAndPlotDigital() {
  const data = await api('/api/charts/digital-churn');
  if (!data) return;
  Plotly.newPlot('chart-digital', [{
    type: 'bar', x: data.map(d => d.digital_tier), y: data.map(d => d.churn_rate),
    text: data.map(d => d.churn_rate + '%'), textposition: 'outside',
    marker: { color: data.map(d => d.churn_rate), colorscale: [[0,'#bbf7d0'],[1,'#fca5a5']], showscale: false },
    hovertemplate: '<b>%{x}</b><br>Churn Rate: %{y:.1f}%<extra></extra>',
  }], layout({ yaxis: { title: 'Churn Rate (%)', ...BASE_LAYOUT.yaxis } }), PLOT_CONFIG);
}

async function fetchAndPlotProducts() {
  const data = await api('/api/charts/product-retention');
  if (!data) return;
  Plotly.newPlot('chart-products', [
    {
      type: 'bar', name: 'Retained',
      x: data.map(d => d.num_products), y: data.map(d => d.retained),
      marker: { color: '#16a34a' },
      hovertemplate: '<b>%{x} products</b><br>Retained: %{y:,}<extra></extra>',
    },
    {
      type: 'bar', name: 'Churned',
      x: data.map(d => d.num_products), y: data.map(d => d.churned),
      marker: { color: '#dc2626' },
      hovertemplate: '<b>%{x} products</b><br>Churned: %{y:,}<extra></extra>',
    },
  ], layout({ barmode: 'stack', xaxis: { title: 'Number of Products', ...BASE_LAYOUT.xaxis }, yaxis: { title: 'Customers', ...BASE_LAYOUT.yaxis } }), PLOT_CONFIG);
}

async function fetchAndPlotHeatmap() {
  const raw       = await api('/api/charts/age-segment-heatmap');
  if (!raw || raw.length === 0) return;
  const ageGroups = [...new Set(raw.map(d => d.age_group))];
  const segments  = [...new Set(raw.map(d => d.segment))];
  const z = ageGroups.map(ag => segments.map(s => {
    const found = raw.find(d => d.age_group === ag && d.segment === s);
    return found ? found.value : 0;
  }));
  Plotly.newPlot('chart-heatmap', [{
    type: 'heatmap', z, x: segments, y: ageGroups,
    colorscale: [[0,'#f0fdf4'],[0.5,'#fef9c3'],[1,'#fee2e2']],
    text: z.map(row => row.map(v => v.toFixed(1) + '%')),
    texttemplate: '%{text}', showscale: true,
    colorbar: { title: 'Churn %', tickfont: FONT },
    hovertemplate: '<b>%{y} × %{x}</b><br>Churn Rate: %{z:.1f}%<extra></extra>',
  }], layout({ height: 350, margin: { t: 20, b: 60, l: 60, r: 60 } }), PLOT_CONFIG);
}

async function fetchAndPlotCreditScore() {
  const data = await api('/api/charts/credit-score');
  if (!data) return;
  const binned = (arr, bins = 30) => {
    const min = Math.min(...arr), max = Math.max(...arr), step = (max - min) / bins;
    const counts = Array(bins).fill(0), xs = [];
    for (let i = 0; i < bins; i++) xs.push(min + i * step + step / 2);
    arr.forEach(v => { const idx = Math.min(bins - 1, Math.floor((v - min) / step)); counts[idx]++; });
    return { xs, counts };
  };
  const ch = binned(data.churned), re = binned(data.retained);
  Plotly.newPlot('chart-credit', [
    { type: 'bar', name: 'Churned',  x: ch.xs, y: ch.counts, marker: { color: 'rgba(220,38,38,.7)' }, hovertemplate: 'Score ~%{x:.0f}<br>Churned: %{y}<extra></extra>' },
    { type: 'bar', name: 'Retained', x: re.xs, y: re.counts, marker: { color: 'rgba(22,163,74,.5)'  }, hovertemplate: 'Score ~%{x:.0f}<br>Retained: %{y}<extra></extra>' },
  ], layout({ barmode: 'overlay', xaxis: { title: 'Credit Score', ...BASE_LAYOUT.xaxis }, yaxis: { title: 'Customers', ...BASE_LAYOUT.yaxis } }), PLOT_CONFIG);
}

// ── Gauge chart ───────────────────────────────────────────────
function renderGauge(prob, riskLevel) {
  const clr = RISK_CLR[riskLevel] || '#94a3b8';
  Plotly.newPlot('chart-gauge', [{
    type: 'indicator', mode: 'gauge+number',
    value: prob,
    number: { suffix: '%', font: { size: 32, ...FONT } },
    gauge: {
      axis: { range: [0, 100], tickfont: FONT },
      bar: { color: clr, thickness: 0.3 },
      bgcolor: 'white',
      steps: [
        { range: [0, 25],   color: '#f0fdf4' },
        { range: [25, 50],  color: '#fefce8' },
        { range: [50, 75],  color: '#fff7ed' },
        { range: [75, 100], color: '#fef2f2' },
      ],
      threshold: { line: { color: clr, width: 4 }, thickness: 0.75, value: prob },
    },
  }], layout({ height: 240, margin: { t: 20, b: 20, l: 30, r: 30 } }), PLOT_CONFIG);
}

// ── Utility ───────────────────────────────────────────────────
async function api(url) {
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  } catch (err) {
    console.error(`API error [${url}]:`, err);
    return null;
  }
}
