/* ============================================================
   DeepScan Aurora — Frontend JavaScript
   Handles drag-and-drop, file preview, API calls, and Aurora UI
   ============================================================ */

const dropZone      = document.getElementById('drop-zone');
const fileInput     = document.getElementById('file-input');
const browseBtn     = document.getElementById('browse-btn');
const uploadCard    = document.getElementById('upload-card');
const previewArea   = document.getElementById('preview-area');
const previewBox    = document.getElementById('preview-box');
const fileInfoEl    = document.getElementById('file-info');
const clearBtn      = document.getElementById('clear-btn');
const analyzeBtn    = document.getElementById('analyze-btn');
const loadingOverlay= document.getElementById('loading-overlay');
const progressFill  = document.getElementById('progress-fill');
const progressLbl   = document.getElementById('loading-text');
const resultsSection= document.getElementById('results-section');
const againBtn      = document.getElementById('again-btn');

let selectedFile = null;

// ── Open file picker ──────────────────────────────────────────
browseBtn.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('click', (e) => {
  if (e.target === browseBtn) return;
  fileInput.click();
});

fileInput.addEventListener('change', () => {
  if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
});

// ── Drag & drop ───────────────────────────────────────────────
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
['dragleave', 'dragend'].forEach(ev =>
  dropZone.addEventListener(ev, () => dropZone.classList.remove('drag-over'))
);
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f) handleFile(f);
});

// ── Handle selected file ──────────────────────────────────────
function handleFile(file) {
  selectedFile = file;

  // Show preview
  previewBox.innerHTML = '';
  const isVideo = file.type.startsWith('video/');
  const isImage = file.type.startsWith('image/');
  const objectURL = URL.createObjectURL(file);

  if (isImage) {
    const img = document.createElement('img');
    img.src = objectURL;
    img.alt = 'Preview';
    previewBox.appendChild(img);
  } else if (isVideo) {
    const vid = document.createElement('video');
    vid.src = objectURL;
    vid.controls = true;
    vid.muted = true;
    previewBox.appendChild(vid);
  } else {
    previewBox.innerHTML = `<p style="color:#94a3b8;padding:2rem;">No visual preview available</p>`;
  }

  // File metadata
  fileInfoEl.innerHTML = `
    <span class="meta-tag">📄 ${file.name}</span>
    <span class="meta-tag">💾 ${formatSize(file.size)}</span>
    <span class="meta-tag">🏷️ ${file.type || 'unknown'}</span>
  `;

  // Show preview area, hide drop zone
  dropZone.classList.add('hidden');
  previewArea.classList.remove('hidden');
  resultsSection.classList.add('hidden');
  loadingOverlay.classList.add('hidden');
}

// ── Clear / Reset ─────────────────────────────────────────────
clearBtn.addEventListener('click', reset);
againBtn.addEventListener('click', reset);

function reset() {
  selectedFile = null;
  fileInput.value = '';
  previewBox.innerHTML = '';
  fileInfoEl.innerHTML = '';
  
  previewArea.classList.add('hidden');
  dropZone.classList.remove('hidden');
  resultsSection.classList.add('hidden');
  loadingOverlay.classList.add('hidden');
  
  // Reset scroll to top
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ── Analyze ───────────────────────────────────────────────────
analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  loadingOverlay.classList.remove('hidden');
  resultsSection.classList.add('hidden');

  const isVideo = selectedFile.type.startsWith('video/');
  progressLbl.textContent = isVideo
    ? 'Extracting Frame Data...'
    : 'Running Neural Inference...';

  // Fake smooth progress animation
  let prog = 0;
  progressFill.style.width = '0%';
  const ticker = setInterval(() => {
    prog = Math.min(prog + (isVideo ? 0.3 : 1.5), 90);
    progressFill.style.width = prog + '%';
  }, 100);

  try {
    const formData = new FormData();
    formData.append('file', selectedFile);

    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json();

    clearInterval(ticker);
    progressFill.style.width = '100%';
    progressLbl.textContent = 'Analysis Complete';

    setTimeout(() => {
      loadingOverlay.classList.add('hidden');
      processResults(data);
    }, 600);
  } catch (err) {
    clearInterval(ticker);
    loadingOverlay.classList.add('hidden');
    showError('Network error — is the local server running?');
  } finally {
    analyzeBtn.disabled = false;
  }
});

// ── Render Results ────────────────────────────────────────────
function processResults(data) {
  if (data.error) { showError(data.error); return; }

  const isFake = data.label === 'FAKE';

  // Verdict Badge
  const badge = document.getElementById('v-badge');
  badge.className = 'verdict-badge ' + (isFake ? 'badge-fake' : 'badge-real');
  badge.innerHTML = isFake 
    ? `<span style="font-size:1.2em">⚠️</span> Deepfake Detected` 
    : `<span style="font-size:1.2em">✔️</span> Authentic Media`;

  // Verdict Text
  const title = document.getElementById('v-title');
  title.textContent = data.label;
  title.className = 'verdict-title ' + (isFake ? 'fake' : 'real');

  document.getElementById('v-sub').textContent = 
    `Overall Confidence: ${data.confidence.toFixed(1)}% — Analyzed as ${data.type}`;

  // Risk Score
  const riskScore = data.risk_score || 0;
  const riskVal = document.getElementById('risk-val');
  const riskLbl = document.getElementById('risk-label');
  
  riskVal.textContent = riskScore.toFixed(0);
  if (riskScore >= 70) {
    riskVal.className = 'risk-val high';
    riskLbl.textContent = 'High Manipulation Risk';
    riskLbl.style.color = 'var(--fake-color)';
  } else if (riskScore >= 40) {
    riskVal.className = 'risk-val med';
    riskLbl.textContent = 'Moderate Anomaly Risk';
    riskLbl.style.color = '#f59e0b';
  } else {
    riskVal.className = 'risk-val low';
    riskLbl.textContent = 'Low Risk (Authentic)';
    riskLbl.style.color = 'var(--real-color)';
  }

  // Probabilities
  const fakePct = data.fake_prob || 0;
  const realPct = data.real_prob || 0;

  document.getElementById('prob-f-val').textContent = fakePct.toFixed(1) + '%';
  document.getElementById('prob-r-val').textContent = realPct.toFixed(1) + '%';

  // Trigger Fill Animation
  requestAnimationFrame(() => {
    document.getElementById('prob-f-fill').style.width = fakePct + '%';
    document.getElementById('prob-r-fill').style.width = realPct + '%';
  });

  // AI Logic Notes
  const logicList = document.getElementById('logic-list');
  logicList.innerHTML = '';
  let reasons = data.dynamic_reasons || [];
  if (reasons.length === 0) {
    reasons.push(isFake ? "Inconsistent pixel distributions detected" : "Natural video/image properties verified");
  }
  reasons.forEach(r => {
    const li = document.createElement('li');
    li.textContent = r;
    logicList.appendChild(li);
  });

  // Heatmap
  const hmPanel = document.getElementById('heatmap-panel');
  if (data.heatmap) {
    document.getElementById('heatmap-img').src = data.heatmap + '?t=' + Date.now();
    hmPanel.classList.remove('hidden');
  } else {
    hmPanel.classList.add('hidden');
  }

  // Video Specifics
  const statsPanel = document.getElementById('stats-panel');
  const suspPanel = document.getElementById('susp-panel');
  const fcPanel = document.getElementById('fc-panel');
  const mmPanel = document.getElementById('mm-panel');
  const videoVisPanel = document.getElementById('video-visuals-panel');

  if (data.type === 'video') {
    statsPanel.classList.remove('hidden');
    videoVisPanel.classList.remove('hidden');

    // Stats Row
    document.getElementById('stats-row-content').innerHTML = buildStats([
      { val: data.total_frames, lbl: 'Total Frames' },
      { val: data.analysed_frames, lbl: 'Processed' },
      { val: data.fake_frames, lbl: 'Fake Frames', color: isFake ? 'var(--fake-color)' : '' },
      { val: data.real_frames, lbl: 'Real Frames', color: !isFake ? 'var(--real-color)' : '' },
      { val: data.fps + ' fps', lbl: 'Frame Rate' }
    ]);

    // Face Consistency
    if (data.face_consistency) {
      fcPanel.classList.remove('hidden');
      const fcVal = document.getElementById('fc-val');
      const fcStat = document.getElementById('fc-status');
      const score = data.face_consistency.score;
      const isAnomaly = data.face_consistency.anomaly;

      fcVal.textContent = score.toFixed(2);
      fcVal.className = 'fc-score ' + (isAnomaly ? 'anomaly' : 'normal');
      fcStat.textContent = isAnomaly ? 'Instability Detected' : 'Stable Geometry';
      fcStat.className = 'fc-status ' + (isAnomaly ? 'anomaly' : 'normal');
    } else {
      fcPanel.classList.add('hidden');
    }

    // Suspicious Frames
    const sGrid = document.getElementById('susp-gallery');
    sGrid.innerHTML = '';
    if (data.suspicious_frames && data.suspicious_frames.length > 0) {
      suspPanel.classList.remove('hidden');
      data.suspicious_frames.forEach(sf => {
        const reasonHTML = sf.reason ? `<div class="susp-reason">${sf.reason}</div>` : '';
        sGrid.innerHTML += `
          <div class="susp-thumb">
            <div class="img-wrap">
              <img src="${sf.src}?t=${Date.now()}" alt="Frame">
              <div class="susp-label">${sf.fake_prob}% FAKE</div>
            </div>
            ${reasonHTML}
          </div>
        `;
      });
    } else {
      suspPanel.classList.add('hidden');
    }

    // Render Chart
    if (window.frameChart) window.frameChart.destroy();
    const ctx = document.getElementById('f-chart').getContext('2d');
    window.frameChart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ['Fake Frames', 'Real Frames'],
        datasets: [{
          data: [data.fake_frames, data.real_frames],
          backgroundColor: ['#ff0844', '#00f2fe'],
          borderRadius: 8,
          borderSkipped: false
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: { 
            beginAtZero: true, 
            grid: { color: 'rgba(255,255,255,0.05)' },
            ticks: { color: '#94a3b8' } 
          },
          x: {
            grid: { display: false },
            ticks: { color: '#f8fafc', font: { weight: 'bold' } }
          }
        }
      }
    });

    // Interactive Timeline
    const tStrip = document.getElementById('t-strip');
    const tImg = document.getElementById('t-img');
    const tOver = document.getElementById('t-overlay');
    tStrip.innerHTML = '';

    if (data.timeline_frames_data && data.timeline_frames_data.length > 0) {
      // Init View
      const initF = data.timeline_frames_data[0];
      tImg.src = initF.src + '?t=' + Date.now();
      tImg.style.display = 'block';
      tOver.textContent = initF.label === 'F' ? 'MANIPULATED' : 'AUTHENTIC';
      tOver.style.background = initF.label === 'F' ? 'rgba(255,8,68,0.9)' : 'rgba(0,242,254,0.9)';

      data.timeline_frames_data.forEach(t => {
        const dot = document.createElement('div');
        dot.className = 't-dot ' + (t.label === 'F' ? 'f' : 'r');
        
        dot.onclick = () => {
          tImg.src = t.src + '?t=' + Date.now();
          tOver.textContent = t.label === 'F' ? 'MANIPULATED' : 'AUTHENTIC';
          tOver.style.background = t.label === 'F' ? 'rgba(255,8,68,0.9)' : 'rgba(0,242,254,0.9)';
          
          document.querySelectorAll('.t-dot').forEach(d => d.classList.remove('active'));
          dot.classList.add('active');
        };
        tStrip.appendChild(dot);
      });
      if (tStrip.firstChild) tStrip.firstChild.classList.add('active');
    }

  } else {
    // Image Mode Cleanup
    statsPanel.classList.add('hidden');
    videoVisPanel.classList.add('hidden');
    fcPanel.classList.add('hidden');
    suspPanel.classList.add('hidden');
  }

  // Multi-Model (Both)
  if (data.multi_model) {
    mmPanel.classList.remove('hidden');
    const mmList = document.getElementById('mm-list');
    mmList.innerHTML = '';
    
    data.multi_model.models.forEach(m => {
      const mmf = m.label === 'Fake';
      mmList.innerHTML += `
        <div class="mm-item ${mmf ? 'fake' : 'real'}">
          <span class="mm-name">${m.name}</span>
          <span class="mm-pred ${mmf ? 'fake' : 'real'}">${m.label} (${m.fake_prob}%)</span>
        </div>
      `;
    });
  } else {
    mmPanel.classList.add('hidden');
  }

  document.getElementById('report-btn').onclick = () => generateReport(data);

  // Show Results & Scroll
  resultsSection.classList.remove('hidden');
  
  // Smooth scroll down to results slightly
  setTimeout(() => {
    window.scrollTo({ 
      top: document.querySelector('.main-dashboard').offsetTop - 50, 
      behavior: 'smooth' 
    });
  }, 100);
}

function buildStats(items) {
  return items.map(({ val, lbl, color }) => `
    <div class="stat-box">
      <div class="stat-val" style="${color ? 'color:' + color : ''}">${val}</div>
      <div class="stat-lbl">${lbl}</div>
    </div>
  `).join('');
}

function showError(msg) {
  const badge = document.getElementById('v-badge');
  badge.className = 'verdict-badge';
  badge.style.cssText = 'background:rgba(245,158,11,0.15);color:#f59e0b;border:1px solid rgba(245,158,11,0.3)';
  badge.innerHTML = '⚠ Error';

  document.getElementById('v-title').textContent = 'System Fault';
  document.getElementById('v-title').className = 'verdict-title';
  document.getElementById('v-sub').textContent = msg;

  document.getElementById('score-grid-container').classList.add('hidden');
  document.getElementById('stats-panel').classList.add('hidden');
  document.getElementById('video-visuals-panel').classList.add('hidden');
  document.getElementById('heatmap-panel').classList.add('hidden');
  document.getElementById('fc-panel').classList.add('hidden');
  document.getElementById('susp-panel').classList.add('hidden');
  document.getElementById('mm-panel').classList.add('hidden');
  document.querySelector('.analysis-grid').children[0].classList.add('hidden'); // logic list hide

  resultsSection.classList.remove('hidden');
}

// ── Report Gen ────────────────────────────────────────────────
function generateReport(data) {
  let content = `DeepScan Aurora Neural Analysis Report\n`;
  content += `======================================\n\n`;
  content += `File: ${data.filename || 'Unknown'}\n`;
  content += `Classification Verdict: ${data.label}\n`;
  content += `Neural Confidence: ${data.confidence.toFixed(2)}%\n`;
  content += `Deepfake Probability: ${data.fake_prob}%\n`;
  content += `Authentic Probability: ${data.real_prob}%\n\n`;
  
  if (data.type === 'video') {
    content += `[ Video Metrics ]\n`;
    content += `Analyzed Frames: ${data.analysed_frames} / ${data.total_frames}\n`;
    content += `Suspicious Frames Found: ${data.fake_frames}\n`;
    content += `Duration: ${data.duration_sec} sec entirely.\n`;
    content += `FPS Processing: ${data.fps}\n\n`;
  }

  content += `[ Neural Findings ]\n`;
  const list = document.querySelectorAll('#logic-list li');
  list.forEach(li => content += `- ${li.textContent}\n`);

  content += `\nReport generated securely by DeepScan System.`;

  const blob = new Blob([content], { type: 'text/plain' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `DeepScan_RiskReport.txt`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// ── Helpers ───────────────────────────────────────────────────
function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}
