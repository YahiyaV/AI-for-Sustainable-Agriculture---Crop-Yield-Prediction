/**
 * CropVision AI — Enhanced Dashboard Client v2
 * ================================================
 * Handles: Predictions, Scenarios, 5-Year Forecasts,
 *          Profit Calculator, SHAP, Heatmap, Tabs
 */

const API = '';
let scenarioChart, shapChart, forecastChart, profitChart;

// ─── Init ────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initSliders();
    initCharts();
    loadAll();
});

// ─── Tab Navigation ──────────────────────────────────────────────────
function initTabs() {
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            btn.classList.add('active');
            document.getElementById('tab-' + btn.dataset.tab).classList.add('active');

            // Load data for the tab if needed
            if (btn.dataset.tab === 'forecast') loadForecast();
            if (btn.dataset.tab === 'heatmap') loadHeatmap();
            if (btn.dataset.tab === 'profit') loadPrices();
        });
    });
}

// ─── Slider Setup ────────────────────────────────────────────────────
function initSliders() {
    const ts = document.getElementById('tempSlider');
    const rs = document.getElementById('rainSlider');
    const tv = document.getElementById('tempValue');
    const rv = document.getElementById('rainValue');

    ts.addEventListener('input', () => {
        const v = parseFloat(ts.value);
        tv.textContent = (v >= 0 ? '+' : '') + v.toFixed(1) + '\u00B0C';
        tv.style.color = v > 2 ? '#f87171' : v > 0 ? '#fbbf24' : v < 0 ? '#60a5fa' : '#34d399';
    });
    rs.addEventListener('input', () => {
        const v = parseFloat(rs.value);
        rv.textContent = (v >= 0 ? '+' : '') + v + '%';
        rv.style.color = v < -20 ? '#f87171' : v < 0 ? '#fbbf24' : v > 0 ? '#60a5fa' : '#34d399';
    });

    [ts, rs].forEach(el => el.addEventListener('change', fetchPrediction));
    document.getElementById('cropSelect').addEventListener('change', () => { fetchPrediction(); loadScenarios(); loadHeatmap(); loadForecast(); });
    document.getElementById('regionSelect').addEventListener('change', () => { fetchPrediction(); updateRegionProfile(); loadForecast(); });
    document.getElementById('modelSelect').addEventListener('change', () => { fetchPrediction(); loadScenarios(); loadHeatmap(); loadForecast(); updateModelBadge(); });
    document.getElementById('fertilizerToggle').addEventListener('change', fetchPrediction);
    document.getElementById('irrigationToggle').addEventListener('change', fetchPrediction);
}

function setScenario(t, r) {
    const ts = document.getElementById('tempSlider');
    const rs = document.getElementById('rainSlider');
    ts.value = t; rs.value = r;
    ts.dispatchEvent(new Event('input'));
    rs.dispatchEvent(new Event('input'));
    fetchPrediction();
}

// ─── Fetch Prediction ────────────────────────────────────────────────
async function fetchPrediction() {
    const p = getParams();
    try {
        const r = await fetch(`${API}/api/predict?region=${enc(p.region)}&crop=${p.crop}&temp_delta=${p.td}&rain_delta=${p.rd}&fertilizer=${p.fert}&irrigation=${p.irrig}&model=${p.model}`);
        const j = await r.json();
        if (j.status === 'ok') updateYieldDisplay(j.data);
    } catch (e) { console.error('Predict:', e); }
}

function getParams() {
    return {
        region: document.getElementById('regionSelect').value,
        crop: document.getElementById('cropSelect').value,
        td: parseFloat(document.getElementById('tempSlider').value),
        rd: parseFloat(document.getElementById('rainSlider').value),
        fert: document.getElementById('fertilizerToggle').checked ? 1 : 0,
        irrig: document.getElementById('irrigationToggle').checked ? 1 : 0,
        model: document.getElementById('modelSelect').value,
    };
}
function enc(s) { return encodeURIComponent(s); }

// ─── Update Yield Display ────────────────────────────────────────────
function updateYieldDisplay(d) {
    animateNum('yieldNumber', d.yield_prediction, 2);
    document.getElementById('baselineYield').textContent = d.baseline_yield.toFixed(2);

    const imp = document.getElementById('impactValue');
    imp.textContent = (d.impact_pct >= 0 ? '+' : '') + d.impact_pct.toFixed(1) + '%';
    imp.className = 'comp-value impact' + (d.impact_pct < 0 ? ' negative' : '');

    // Confidence
    document.getElementById('confidenceBadge').textContent = '\u00B1' + d.confidence_std.toFixed(2);
    document.getElementById('confidenceRange').textContent = d.confidence_lower.toFixed(2) + ' - ' + d.confidence_upper.toFixed(2);

    // Yield bar
    const maxY = d.crop === 'Sugarcane' ? 100 : 8;
    document.getElementById('yieldBar').style.width = Math.min(100, (d.yield_prediction / maxY) * 100) + '%';
    document.getElementById('yieldMeta').textContent = `${d.crop} in ${d.region} | ${d.scenario_temp.toFixed(1)}\u00B0C, ${d.scenario_rain.toFixed(0)}mm`;
    updateRegionProfile();
}

function animateNum(id, target, dec) {
    const el = document.getElementById(id);
    const cur = parseFloat(el.textContent) || 0;
    const start = performance.now();
    const dur = 500;
    (function step(now) {
        const p = Math.min((now - start) / dur, 1);
        const e = 1 - Math.pow(1 - p, 3);
        el.textContent = (cur + (target - cur) * e).toFixed(dec);
        if (p < 1) requestAnimationFrame(step);
    })(start);
}

// ─── Chart Initialization ────────────────────────────────────────────
function initCharts() {
    Chart.defaults.color = '#9ca3af';
    Chart.defaults.borderColor = 'rgba(255,255,255,0.06)';
    Chart.defaults.font.family = "'Inter', sans-serif";

    const gridOpts = { color: 'rgba(255,255,255,0.04)' };
    const tooltipOpts = { backgroundColor: 'rgba(17,24,39,0.95)', borderColor: 'rgba(52,211,153,0.3)', borderWidth: 1, titleFont: { weight: '600' } };

    // Scenario Chart
    scenarioChart = new Chart(document.getElementById('scenarioChart'), {
        type: 'bar',
        data: { labels: [], datasets: [{ label: 'Yield', data: [], backgroundColor: [], borderWidth: 0, borderRadius: 6, borderSkipped: false }] },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { display: false }, tooltip: {
                    ...tooltipOpts, callbacks: {
                        afterLabel: ctx => { const s = scenarioChart._data?.[ctx.dataIndex]; return s ? `Impact: ${s.impact_pct >= 0 ? '+' : ''}${s.impact_pct}%` : ''; }
                    }
                }
            },
            scales: { y: { beginAtZero: true, grid: gridOpts, title: { display: true, text: 'Yield (t/ha)', font: { size: 10 } } }, x: { grid: { display: false } } },
            animation: { duration: 700, easing: 'easeOutQuart' }
        }
    });

    // SHAP Chart
    shapChart = new Chart(document.getElementById('shapChart'), {
        type: 'bar',
        data: { labels: [], datasets: [{ label: 'Importance', data: [], backgroundColor: [], borderWidth: 0, borderRadius: 4, borderSkipped: false }] },
        options: {
            indexAxis: 'y', responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false }, tooltip: tooltipOpts },
            scales: { x: { beginAtZero: true, grid: gridOpts, title: { display: true, text: 'Mean |SHAP|', font: { size: 9 } } }, y: { grid: { display: false }, ticks: { font: { size: 9 } } } },
            animation: { duration: 900, easing: 'easeOutQuart' }
        }
    });

    // Forecast Chart
    forecastChart = new Chart(document.getElementById('forecastChart'), {
        type: 'line',
        data: { labels: [], datasets: [] },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { labels: { usePointStyle: true, padding: 15, font: { size: 11 } } }, tooltip: tooltipOpts },
            scales: { y: { grid: gridOpts, title: { display: true, text: 'Yield (t/ha)', font: { size: 10 } } }, x: { grid: { display: false }, title: { display: true, text: 'Year', font: { size: 10 } } } },
            animation: { duration: 1000, easing: 'easeOutQuart' }
        }
    });

    // Profit Chart
    profitChart = new Chart(document.getElementById('profitChart'), {
        type: 'line',
        data: { labels: [], datasets: [] },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { labels: { usePointStyle: true, padding: 15, font: { size: 11 } } }, tooltip: {
                    ...tooltipOpts, callbacks: {
                        label: ctx => `${ctx.dataset.label}: \u20B9${ctx.parsed.y.toLocaleString()}`
                    }
                }
            },
            scales: { y: { grid: gridOpts, title: { display: true, text: 'Profit (INR)', font: { size: 10 } }, ticks: { callback: v => '\u20B9' + (v / 1000).toFixed(0) + 'K' } }, x: { grid: { display: false } } },
            animation: { duration: 1000 }
        }
    });
}

// ─── Load All Data ───────────────────────────────────────────────────
async function loadAll() {
    await Promise.all([loadSHAP(), loadScenarios(), loadReport(), loadHeatmap(), loadPrices(), loadForecast()]);
    updateRegionProfile();
    fetchPrediction();
    updateModelBadge();
}

// ─── SHAP ────────────────────────────────────────────────────────────
async function loadSHAP() {
    try {
        const r = await (await fetch(`${API}/api/feature-importance`)).json();
        if (r.status !== 'ok') return;
        const top = r.data.slice(0, 12).reverse();
        shapChart.data.labels = top.map(d => d.feature);
        shapChart.data.datasets[0].data = top.map(d => d.importance);
        shapChart.data.datasets[0].backgroundColor = top.map((_, i) => {
            const t = i / (top.length - 1);
            return `rgba(${Math.round(52 + t * 0)}, ${Math.round(140 + t * 71)}, ${Math.round(80 + t * 73)}, 0.7)`;
        });
        shapChart.update();
    } catch (e) { console.error('SHAP:', e); }
}

// ─── Scenarios ───────────────────────────────────────────────────────
async function loadScenarios() {
    const p = getParams();
    try {
        const r = await (await fetch(`${API}/api/scenarios?crop=${p.crop}&region=${enc(p.region)}&model=${p.model}`)).json();
        if (r.status !== 'ok') return;
        scenarioChart._data = r.data;
        scenarioChart.data.labels = r.data.map(d => d.name);
        scenarioChart.data.datasets[0].data = r.data.map(d => d.yield);
        scenarioChart.data.datasets[0].backgroundColor = r.data.map(d =>
            d.impact_pct >= 0 ? 'rgba(52,211,153,0.7)' : d.impact_pct > -10 ? 'rgba(251,191,36,0.7)' : d.impact_pct > -20 ? 'rgba(251,146,60,0.7)' : 'rgba(248,113,113,0.7)'
        );
        scenarioChart.update();

        // Scenario table
        document.getElementById('scenarioTable').innerHTML = `<table>
            <thead><tr><th>Scenario</th><th>Temp</th><th>Rain</th><th>Yield</th><th>Impact</th><th>Range</th></tr></thead>
            <tbody>${r.data.map(d => `<tr>
                <td>${d.name}</td>
                <td>${d.temp_delta >= 0 ? '+' : ''}${d.temp_delta}\u00B0C</td>
                <td>${d.rain_delta >= 0 ? '+' : ''}${d.rain_delta}%</td>
                <td><strong>${d.yield.toFixed(2)}</strong> t/ha</td>
                <td style="color:${d.impact_pct >= 0 ? '#34d399' : '#f87171'}">${d.impact_pct >= 0 ? '+' : ''}${d.impact_pct.toFixed(1)}%</td>
                <td style="color:#9ca3af">${d.confidence_lower.toFixed(2)} - ${d.confidence_upper.toFixed(2)}</td>
            </tr>`).join('')}</tbody></table>`;
    } catch (e) { console.error('Scenarios:', e); }
}

// ─── Training Report ─────────────────────────────────────────────────
async function loadReport() {
    try {
        const r = await (await fetch(`${API}/api/training-report`)).json();
        if (r.status !== 'ok') return;
        const d = r.data;
        const m = d.ensemble_metrics || d.xgboost_metrics;
        document.getElementById('metricR2').textContent = m.r2.toFixed(4);
        document.getElementById('metricMAE').textContent = m.mae.toFixed(4);
        document.getElementById('metricRMSE').textContent = m.rmse.toFixed(4);
        document.getElementById('metricMAPE').textContent = m.mape.toFixed(1) + '%';

        document.getElementById('modelBadge').innerHTML = '<span class="badge-dot"></span>Ensemble R\u00B2=' + m.r2.toFixed(3);
        document.getElementById('dataBadge').innerHTML = '<span class="badge-dot blue"></span>' + (d.dataset?.total_samples || '').toLocaleString() + ' samples';

        // Model comparison
        const models = [
            { name: 'XGBoost', r2: d.xgboost_metrics?.r2 },
            { name: 'LightGBM', r2: d.lightgbm_metrics?.r2 },
            { name: 'RandomForest', r2: d.randomforest_metrics?.r2 },
            { name: 'Ensemble', r2: d.ensemble_metrics?.r2 },
            { name: 'PyTorch DNN', r2: d.pytorch_metrics?.r2 },
        ].filter(m => m.r2 !== undefined);

        document.getElementById('modelCompare').innerHTML = models.map(m =>
            `<div class="model-compare-row"><span class="name">${m.name}</span><span class="r2" style="color:${m.r2 > 0.9 ? '#34d399' : m.r2 > 0.8 ? '#fbbf24' : '#f87171'}">${m.r2.toFixed(4)}</span></div>`
        ).join('');
    } catch (e) { console.error('Report:', e); }
}

// ─── Heatmap ─────────────────────────────────────────────────────────
async function loadHeatmap() {
    const p = getParams();
    try {
        const r = await (await fetch(`${API}/api/heatmap?crop=${p.crop}&temp_delta=${p.td}&rain_delta=${p.rd}&model=${p.model}`)).json();
        if (r.status !== 'ok') return;
        renderHeatmap(r.data);
    } catch (e) { console.error('Heatmap:', e); }
}

function renderHeatmap(data) {
    const grid = document.getElementById('heatmapGrid');
    const mx = Math.max(...data.map(d => d.yield)), mn = Math.min(...data.map(d => d.yield));
    grid.innerHTML = data.map(d => {
        const norm = mx > mn ? (d.yield - mn) / (mx - mn) : 0.5;
        let r, g, b;
        if (norm > 0.5) { const t = (norm - 0.5) * 2; r = Math.round(251 * (1 - t) + 52 * t); g = Math.round(191 * (1 - t) + 211 * t); b = Math.round(36 * (1 - t) + 153 * t); }
        else { const t = norm * 2; r = Math.round(248 * (1 - t) + 251 * t); g = Math.round(113 * (1 - t) + 191 * t); b = Math.round(113 * (1 - t) + 36 * t); }
        const ic = d.impact_pct >= 0 ? '#34d399' : '#f87171';
        return `<div class="heatmap-cell" style="background:rgba(${r},${g},${b},0.12);border-color:rgba(${r},${g},${b},0.2)"
            onclick="document.getElementById('regionSelect').value='${d.region}';fetchPrediction();updateRegionProfile()">
            <div class="heatmap-region">${d.region}</div>
            <div class="heatmap-yield" style="color:rgb(${r},${g},${b})">${d.yield.toFixed(2)} t/ha</div>
            <div class="heatmap-impact" style="color:${ic}">${d.impact_pct >= 0 ? '+' : ''}${d.impact_pct.toFixed(1)}%</div>
        </div>`;
    }).join('');
}

// ─── 5-Year Forecast ─────────────────────────────────────────────────
async function loadForecast() {
    const p = getParams();
    try {
        const r = await (await fetch(`${API}/api/forecast?crop=${p.crop}&region=${enc(p.region)}&years=5&model=${p.model}`)).json();
        if (r.status !== 'ok') return;
        forecastChart.data.labels = r.data.map(d => d.year);
        forecastChart.data.datasets = [
            {
                label: 'Predicted Yield',
                data: r.data.map(d => d.yield),
                borderColor: '#34d399', backgroundColor: 'rgba(52,211,153,0.1)',
                fill: false, tension: 0.3, pointRadius: 5, pointBackgroundColor: '#34d399', borderWidth: 2,
            },
            {
                label: 'Upper Bound',
                data: r.data.map(d => d.upper),
                borderColor: 'rgba(96,165,250,0.4)', backgroundColor: 'rgba(96,165,250,0.05)',
                fill: '+1', tension: 0.3, pointRadius: 0, borderWidth: 1, borderDash: [4, 4],
            },
            {
                label: 'Lower Bound',
                data: r.data.map(d => d.lower),
                borderColor: 'rgba(96,165,250,0.4)', backgroundColor: 'transparent',
                fill: false, tension: 0.3, pointRadius: 0, borderWidth: 1, borderDash: [4, 4],
            },
        ];
        forecastChart.update();
    } catch (e) { console.error('Forecast:', e); }
}

// ─── Crop Prices ─────────────────────────────────────────────────────
async function loadPrices() {
    try {
        const r = await (await fetch(`${API}/api/crop-prices`)).json();
        if (r.status !== 'ok') return;
        document.getElementById('priceList').innerHTML = r.data.map(d =>
            `<div class="price-row">
                <span class="crop-name">${d.crop}</span>
                <span class="crop-price">\u20B9${d.msp_per_ton.toLocaleString()}/t</span>
                <span class="crop-trend">+${d.annual_trend_pct}%/yr</span>
            </div>`
        ).join('');
    } catch (e) { console.error('Prices:', e); }
}

// ─── Profit Calculator ───────────────────────────────────────────────
async function calculateProfit() {
    const p = getParams();
    const area = parseFloat(document.getElementById('areaInput').value) || 1;
    const priceInput = document.getElementById('priceInput').value;
    const priceParam = priceInput ? `&price_per_ton=${priceInput}` : '';

    try {
        // Get profit data
        const r = await (await fetch(`${API}/api/profit?crop=${p.crop}&region=${enc(p.region)}&area=${area}&temp_delta=${p.td}&rain_delta=${p.rd}&model=${p.model}${priceParam}`)).json();
        if (r.status !== 'ok') return;
        const d = r.data;
        const sc = d.scenario;
        const bl = d.baseline;

        const profitColor = sc.profit >= 0 ? 'green' : 'red';
        const impactColor = d.profit_impact >= 0 ? 'green' : 'red';

        document.getElementById('profitResults').innerHTML = `
            <div class="profit-card"><div class="label">Revenue</div><div class="value blue">\u20B9${sc.revenue.toLocaleString()}</div><div class="sub">${sc.total_production_tons}t \u00D7 \u20B9${sc.price_per_ton.toLocaleString()}/t</div></div>
            <div class="profit-card"><div class="label">Total Cost</div><div class="value">\u20B9${sc.total_cost.toLocaleString()}</div><div class="sub">\u20B9${sc.cost_per_ha.toLocaleString()}/ha</div></div>
            <div class="profit-card"><div class="label">Net Profit</div><div class="value ${profitColor}">\u20B9${sc.profit.toLocaleString()}</div><div class="sub">ROI: ${sc.roi_percent}%</div></div>
            <div class="profit-card"><div class="label">Profit/ha</div><div class="value ${profitColor}">\u20B9${sc.profit_per_ha.toLocaleString()}</div></div>
            <div class="profit-card"><div class="label">Climate Impact</div><div class="value ${impactColor}">${d.profit_impact >= 0 ? '+' : ''}\u20B9${d.profit_impact.toLocaleString()}</div><div class="sub">vs baseline</div></div>
            <div class="profit-card"><div class="label">Yield</div><div class="value">${sc.yield_tons_per_ha} t/ha</div><div class="sub">${area} ha farm</div></div>
        `;

        // Load future projections for profit chart
        const pr = await (await fetch(`${API}/api/price-projections?crop=${p.crop}&years=5`)).json();
        if (pr.status === 'ok') {
            const proj = pr.data.projections;
            const baseYield = bl.yield_tons_per_ha;
            const scenYield = sc.yield_tons_per_ha;
            const costPerHa = sc.cost_per_ha;

            profitChart.data.labels = proj.map(d => d.year);
            profitChart.data.datasets = [
                {
                    label: 'Scenario Profit',
                    data: proj.map(d => Math.round((scenYield * d.price_per_ton - costPerHa) * area)),
                    borderColor: '#34d399', backgroundColor: 'rgba(52,211,153,0.1)',
                    fill: true, tension: 0.3, pointRadius: 4, borderWidth: 2,
                },
                {
                    label: 'Baseline Profit',
                    data: proj.map(d => Math.round((baseYield * d.price_per_ton - costPerHa) * area)),
                    borderColor: '#60a5fa', backgroundColor: 'rgba(96,165,250,0.05)',
                    fill: true, tension: 0.3, pointRadius: 4, borderWidth: 2, borderDash: [5, 3],
                },
            ];
            profitChart.update();
        }
    } catch (e) { console.error('Profit:', e); }
}

// ─── Region Profile ──────────────────────────────────────────────────
function updateRegionProfile() {
    const region = document.getElementById('regionSelect').value;
    const profiles = {
        "Tamil Nadu": { temp: "28.5\u00B0C", rain: "350 mm", soil: "Clay Loam" },
        "Punjab": { temp: "24.0\u00B0C", rain: "220 mm", soil: "Alluvial" },
        "Uttar Pradesh": { temp: "25.5\u00B0C", rain: "280 mm", soil: "Alluvial" },
        "Maharashtra": { temp: "27.0\u00B0C", rain: "300 mm", soil: "Black Cotton" },
        "Karnataka": { temp: "27.5\u00B0C", rain: "320 mm", soil: "Red Laterite" },
        "Madhya Pradesh": { temp: "26.0\u00B0C", rain: "280 mm", soil: "Black Cotton" },
        "West Bengal": { temp: "26.5\u00B0C", rain: "400 mm", soil: "Alluvial" },
        "Gujarat": { temp: "27.5\u00B0C", rain: "250 mm", soil: "Sandy Loam" },
        "Rajasthan": { temp: "26.5\u00B0C", rain: "150 mm", soil: "Sandy" },
        "Andhra Pradesh": { temp: "28.0\u00B0C", rain: "310 mm", soil: "Red Laterite" },
    };
    const p = profiles[region] || { temp: "--", rain: "--", soil: "--" };
    document.getElementById('regionTemp').textContent = p.temp;
    document.getElementById('regionRain').textContent = p.rain;
    document.getElementById('regionSoil').textContent = p.soil;
}

// ─── Model R² Badge ──────────────────────────────────────────────────
let _modelMetrics = null;
async function updateModelBadge() {
    if (!_modelMetrics) {
        try {
            const r = await (await fetch(`${API}/api/models`)).json();
            if (r.status === 'ok') _modelMetrics = r.data;
        } catch (e) { return; }
    }
    const sel = document.getElementById('modelSelect').value;
    const m = _modelMetrics?.find(d => d.id === sel);
    const badge = document.getElementById('modelR2Badge');
    if (m && m.r2) {
        badge.textContent = `R²=${m.r2.toFixed(4)}`;
        badge.style.color = m.r2 > 0.98 ? '#34d399' : m.r2 > 0.95 ? '#fbbf24' : '#f87171';
        badge.style.display = 'block';
    } else {
        badge.style.display = 'none';
    }

    // Update header badge to show active model
    const modelBadge = document.getElementById('modelBadge');
    const name = m ? m.name : 'Ensemble';
    const r2 = m?.r2 ? m.r2.toFixed(3) : '--';
    modelBadge.innerHTML = `<span class="badge-dot"></span>${name} R²=${r2}`;
}
