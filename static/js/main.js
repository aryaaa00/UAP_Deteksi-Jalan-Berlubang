/**
 * Road Surface Classification — main.js
 * Kelompok 3 · UNPAK
 */
'use strict';

document.addEventListener('DOMContentLoaded', () => {
  initNavbar();
  initCountUp();
  initUpload();
});

/* ─── NAVBAR ─────────────────────────────────────── */
function initNavbar() {
  const nav  = document.getElementById('navbar');
  const ham  = document.getElementById('hamburger');

  window.addEventListener('scroll', () => {
    nav.style.backdropFilter = scrollY > 10 ? 'blur(22px)' : 'blur(18px)';
  });

  ham?.addEventListener('click', () => nav.classList.toggle('open'));

  document.querySelectorAll('.nav-item').forEach(a => {
    a.addEventListener('click', e => {
      const href = a.getAttribute('href');
      if (href?.startsWith('#')) {
        e.preventDefault();
        document.querySelector(href)?.scrollIntoView({ behavior: 'smooth' });
        nav.classList.remove('open');
      }
    });
  });
}

/* ─── COUNT-UP ───────────────────────────────────── */
function initCountUp() {
  const els = document.querySelectorAll('.count-up');
  const obs = new IntersectionObserver(entries => {
    entries.forEach(el => {
      if (!el.isIntersecting) return;
      const target = parseFloat(el.target.dataset.val);
      const dec    = parseInt(el.target.dataset.dec ?? '0');
      animateNum(el.target, target, dec, 1100);
      obs.unobserve(el.target);
    });
  }, { threshold: 0.5 });
  els.forEach(e => obs.observe(e));
}

function animateNum(el, target, dec, ms) {
  const t0 = performance.now();
  const tick = now => {
    const p = Math.min((now - t0) / ms, 1);
    const v = target * (1 - Math.pow(1 - p, 3));
    el.textContent = v.toFixed(dec);
    if (p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ─── UPLOAD + PREDICT ───────────────────────────── */
let file = null;

function initUpload() {
  const drop    = document.getElementById('dropZone');
  const input   = document.getElementById('fileInput');
  const delBtn  = document.getElementById('removeFile');
  const anlzBtn = document.getElementById('analyzeBtn');

  // Open file dialog on click (except interactive children)
  drop.addEventListener('click', e => {
    if (!e.target.closest('.up-btn') && !e.target.closest('.preview-del')) {
      input.click();
    }
  });

  input.addEventListener('change', e => e.target.files[0] && setFile(e.target.files[0]));

  drop.addEventListener('dragover',  e => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', e => {
    e.preventDefault(); drop.classList.remove('over');
    e.dataTransfer.files[0] && setFile(e.dataTransfer.files[0]);
  });

  delBtn?.addEventListener('click', e => { e.stopPropagation(); clearFile(); });
  anlzBtn.addEventListener('click', runPredict);
}

function setFile(f) {
  const ok = ['image/jpeg','image/png','image/bmp','image/tiff','image/webp','image/jpg'];
  if (!ok.includes(f.type)) { alert('Format tidak didukung.'); return; }
  file = f;
  const reader = new FileReader();
  reader.onload = ev => {
    document.getElementById('previewImg').src = ev.target.result;
    document.getElementById('previewName').textContent = f.name;
    document.getElementById('uploadIdle').style.display = 'none';
    document.getElementById('uploadPreview').style.display = 'block';
    document.getElementById('analyzeBtn').disabled = false;
  };
  reader.readAsDataURL(f);
}

function clearFile() {
  file = null;
  document.getElementById('fileInput').value = '';
  document.getElementById('uploadIdle').style.display = 'block';
  document.getElementById('uploadPreview').style.display = 'none';
  document.getElementById('analyzeBtn').disabled = true;
  showState('empty');
}

/* Animasi langkah loading */
const STEPS = ['Preprocessing image…', 'Menghitung GLCM matrix…', 'Mengekstrak fitur tekstur…', 'Menjalankan Random Forest…'];
let stepTimer = null;

async function runPredict() {
  if (!file) return;
  document.getElementById('analyzeBtn').disabled = true;
  showState('loading');

  // Rotasi teks langkah
  let si = 0;
  const stepEl = document.getElementById('spinStep');
  stepEl.textContent = STEPS[0];
  stepTimer = setInterval(() => {
    si = (si + 1) % STEPS.length;
    stepEl.textContent = STEPS[si];
  }, 900);

  try {
    const fd = new FormData();
    fd.append('file', file);
    const res  = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();
    if (!data.success) { alert('Error: ' + (data.error || 'Gagal.')); showState('empty'); return; }
    renderResult(data);
    refreshHistory();
  } catch (err) {
    alert('Tidak dapat menjangkau server. Pastikan Flask berjalan.');
    showState('empty');
  } finally {
    clearInterval(stepTimer);
    document.getElementById('analyzeBtn').disabled = false;
  }
}

function showState(s) {
  const panel   = document.getElementById('resultPanel');
  const empty   = document.getElementById('resEmpty');
  const loading = document.getElementById('resLoading');
  const result  = document.getElementById('resResult');

  empty.style.display   = 'none';
  loading.style.display = 'none';
  result.style.display  = 'none';
  panel.style.alignItems    = 'center';
  panel.style.justifyContent= 'center';

  if (s === 'loading') { loading.style.display = 'flex'; }
  else if (s === 'result') {
    result.style.display = 'flex';
    panel.style.alignItems = 'flex-start';
    panel.style.justifyContent = 'flex-start';
  } else { empty.style.display = 'block'; }
}

function renderResult(d) {
  showState('result');

  document.getElementById('resFilename').textContent = d.filename;
  document.getElementById('verdictValue').textContent = d.label;
  document.getElementById('confPct').textContent = d.confidence + '%';
  document.getElementById('confFill').style.width = d.confidence + '%';
  document.getElementById('resTime').textContent = '⏱ ' + d.waktu;

  // Verdict colour
  const colours = { 'Jalan Bagus': 'var(--green)', 'Jalan Sedang': 'var(--amber)', 'Jalan Rusak': 'var(--rose)' };
  document.getElementById('verdictValue').style.color = colours[d.label] || 'var(--t1)';

  // Badge
  const badge = document.getElementById('resBadge');
  badge.textContent = d.status_label;
  const bmap = { layak: 'badge-layak', cukup: 'badge-cukup', rusak: 'badge-rusak' };
  badge.className = 'res-badge ' + (bmap[d.status] || '');

  // Probability bars
  const probaDiv = document.getElementById('probaRows');
  probaDiv.innerHTML = '';
  Object.entries(d.probabilities).forEach(([k, v]) => {
    const row = document.createElement('div');
    row.className = 'proba-row';
    row.innerHTML = `
      <span class="proba-name">${xss(k)}</span>
      <div class="proba-track"><div class="proba-fill" style="width:0%"></div></div>
      <span class="proba-pct">${v}%</span>`;
    probaDiv.appendChild(row);
    setTimeout(() => row.querySelector('.proba-fill').style.width = v + '%', 60);
  });

  // GLCM features
  const featDiv = document.getElementById('featGrid');
  featDiv.innerHTML = '';
  const labels = { contrast: 'Contrast', correlation: 'Correlation', energy: 'Energy', homogeneity: 'Homogeneity' };
  Object.entries(d.features).forEach(([k, v]) => {
    const el = document.createElement('div');
    el.className = 'feat-item';
    el.innerHTML = `<div class="feat-key">${labels[k] || k}</div><div class="feat-val">${Number(v).toFixed(6)}</div>`;
    featDiv.appendChild(el);
  });
}

/* ─── HISTORY ─────────────────────────────────────── */
async function refreshHistory() {
  try {
    const data = await (await fetch('/history')).json();
    renderHistory(data.history);
  } catch {}
}

function renderHistory(rows) {
  const tbody = document.getElementById('histTbody');
  if (!rows?.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="tbl-empty">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M9 21V9"/></svg>
      Belum ada riwayat</td></tr>`;
    return;
  }
  const cm = { layak: 'tbadge-layak', cukup: 'tbadge-cukup', rusak: 'tbadge-rusak' };
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td style="font-family:var(--ff-mono);color:var(--t3)">${r.id}</td>
      <td style="font-family:var(--ff-mono);color:var(--t1)">${xss(r.filename)}</td>
      <td style="font-weight:600;color:var(--t1)">${xss(r.label)}</td>
      <td>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="flex:1;height:4px;background:var(--card2);border-radius:99px;min-width:50px;overflow:hidden">
            <div style="height:100%;width:${r.confidence}%;background:var(--blue);border-radius:99px"></div>
          </div>
          <span style="font-family:var(--ff-mono);font-size:11px;color:var(--blue)">${r.confidence}%</span>
        </div>
      </td>
      <td style="font-family:var(--ff-mono);font-size:11.5px">${xss(r.waktu)}</td>
      <td><span class="tbadge ${cm[r.status]||''}">${xss(r.status_label)}</span></td>
    </tr>`).join('');
}

function xss(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
