(() => {
  const BLANK_PIXEL = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==';

  const state = {
    families: [],
    currentFamilyId: 'rosa_polar',
    params: {},
    preview: null,
    activeDatasetId: '',
    modelReady: false,
    trainPollTimer: null,
    benchPollTimer: null,
    predictBusy: false,
    predictQueued: false,
    theta: 0,
    drawnPoints: [],
    isDrawing: false,
    lastUploadedFile: null,
    latentVec: [0, 0],
    latentDragging: false,
    morphA: null,
    morphB: null,
    morphRunning: false,
    morphTimer: null,
    morphStep: 0,
    activeTab: 'sim',
    lastLossHistory: [],
    lastLossMetrics: null,
    lastBenchPoints: [],
    lastGtSpectrum: null,
    lastAiSpectrum: null,
    evalImageMode: 'hd',
    lastPredBundle: null,
  };

  const el = {
    btnDemoBootstrap: document.getElementById('btnDemoBootstrap'),
    familySelect: document.getElementById('familySelect'),
    btnDeleteCustom: document.getElementById('btnDeleteCustom'),
    familyDesc: document.getElementById('familyDesc'),
    imageUploadInput: document.getElementById('imageUploadInput'),
    chkUploadAdaptive: document.getElementById('chkUploadAdaptive'),
    chkUploadInvert: document.getElementById('chkUploadInvert'),
    btnReprocessUpload: document.getElementById('btnReprocessUpload'),
    lblInvertImage: document.getElementById('lblInvertImage'),
    invertImageInput: document.getElementById('invertImageInput'),
    btnToggleDrawPad: document.getElementById('btnToggleDrawPad'),
    drawPadBox: document.getElementById('drawPadBox'),
    drawPadCanvas: document.getElementById('drawPadCanvas'),
    btnClearDrawPad: document.getElementById('btnClearDrawPad'),
    btnSaveDrawnContour: document.getElementById('btnSaveDrawnContour'),
    btnInvertDrawn: document.getElementById('btnInvertDrawn'),
    paramsContainer: document.getElementById('paramsContainer'),
    btnResetParams: document.getElementById('btnResetParams'),
    btnRandomParams: document.getElementById('btnRandomParams'),
    btnAppendSample: document.getElementById('btnAppendSample'),
    datasetIdInput: document.getElementById('datasetIdInput'),
    sampleCountInput: document.getElementById('sampleCountInput'),
    datasetImageSizeSelect: document.getElementById('datasetImageSizeSelect'),
    btnGenerateDataset: document.getElementById('btnGenerateDataset'),
    btnDownloadZip: document.getElementById('btnDownloadZip'),
    btnInspectDataset: document.getElementById('btnInspectDataset'),
    datasetStatusText: document.getElementById('datasetStatusText'),
    datasetSelector: document.getElementById('datasetSelector'),
    btnDeleteDataset: document.getElementById('btnDeleteDataset'),
    liveCanvas: document.getElementById('liveCanvas'),
    livePngPreview: document.getElementById('livePngPreview'),
    liveFormulaText: document.getElementById('liveFormulaText'),
    familyEquationText: document.getElementById('familyEquationText'),
    harmonicsTableBody: document.getElementById('harmonicsTableBody'),
    energyBadge: document.getElementById('energyBadge'),
    toggleEpicycles: document.getElementById('toggleEpicycles'),
    galleryGrid: document.getElementById('galleryGrid'),
    epochsInput: document.getElementById('epochsInput'),
    btnTrainModel: document.getElementById('btnTrainModel'),
    btnExportBundle: document.getElementById('btnExportBundle'),
    trainStatusBadge: document.getElementById('trainStatusBadge'),
    trainErrorBadge: document.getElementById('trainErrorBadge'),
    trainIouBadge: document.getElementById('trainIouBadge'),
    lossChart: document.getElementById('lossChart'),
    btnRunBenchmark: document.getElementById('btnRunBenchmark'),
    benchChart: document.getElementById('benchChart'),
    benchStatusText: document.getElementById('benchStatusText'),
    latentPadCanvas: document.getElementById('latentPadCanvas'),
    latent2dVal: document.getElementById('latent2dVal'),
    btnResetLatent: document.getElementById('btnResetLatent'),
    latentNoiseInput: document.getElementById('latentNoiseInput'),
    latentNoiseVal: document.getElementById('latentNoiseVal'),
    btnSetA: document.getElementById('btnSetA'),
    btnSetB: document.getElementById('btnSetB'),
    btnMorphToggle: document.getElementById('btnMorphToggle'),
    morphSlider: document.getElementById('morphSlider'),
    morphStatusText: document.getElementById('morphStatusText'),
    btnUnseenRandom: document.getElementById('btnUnseenRandom'),
    btnSavePosterPng: document.getElementById('btnSavePosterPng'),
    aiPointsCanvas: document.getElementById('aiPointsCanvas'),
    gtPointsCanvas: document.getElementById('gtPointsCanvas'),
    overlayCanvas: document.getElementById('overlayCanvas'),
    aiImageOut: document.getElementById('aiImageOut'),
    gtImageOut: document.getElementById('gtImageOut'),
    aiImgLabel: document.getElementById('aiImgLabel'),
    gtImgLabel: document.getElementById('gtImgLabel'),
    btnEvalModeHd: document.getElementById('btnEvalModeHd'),
    btnEvalModeCnn: document.getElementById('btnEvalModeCnn'),
    inferErrStat: document.getElementById('inferErrStat'),
    inferIouStat: document.getElementById('inferIouStat'),
    spectrumChart: document.getElementById('spectrumChart'),
    invertEstimateNote: document.getElementById('invertEstimateNote'),
    tabBtns: Array.from(document.querySelectorAll('.tab-btn[data-tab]')),
    tabPanes: Array.from(document.querySelectorAll('.tab-pane[data-tab-pane]')),
    tabDatasetDot: document.getElementById('tabDatasetDot'),
    tabModelDot: document.getElementById('tabModelDot'),
    railAppendNote: document.getElementById('railAppendNote'),
    btnGoToEval: document.getElementById('btnGoToEval'),
    evalEmptyCallout: document.getElementById('evalEmptyCallout'),
    btnEvalGoTrain: document.getElementById('btnEvalGoTrain'),
    btnEvalDemo: document.getElementById('btnEvalDemo'),
    btnOpenDrawFromEval: document.getElementById('btnOpenDrawFromEval'),
    inspectorModal: document.getElementById('inspectorModal'),
    btnCloseInspector: document.getElementById('btnCloseInspector'),
    inspectorTensors: document.getElementById('inspectorTensors'),
    inspectorTable: document.getElementById('inspectorTable'),
  };

  function currentSchema() {
    return state.families.find((f) => f.id === state.currentFamilyId) || state.families[0];
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Error HTTP ${res.status}`);
    }
    return data;
  }

  function renderFamilyOptions() {
    el.familySelect.innerHTML = '';
    const groups = new Map();
    for (const fam of state.families) {
      const cat = fam.category || 'Otros';
      if (!groups.has(cat)) groups.set(cat, []);
      groups.get(cat).push(fam);
    }
    for (const [cat, fams] of groups.entries()) {
      const group = document.createElement('optgroup');
      group.label = cat;
      for (const fam of fams) {
        const opt = document.createElement('option');
        opt.value = fam.id;
        opt.textContent = fam.name;
        if (fam.id === state.currentFamilyId) opt.selected = true;
        group.appendChild(opt);
      }
      el.familySelect.appendChild(group);
    }
    el.btnDeleteCustom.disabled = !String(state.currentFamilyId || '').startsWith('custom_');
  }

  function resetParamsToDefault() {
    const schema = currentSchema();
    if (!schema) return;
    state.params = {};
    for (const p of schema.params) {
      state.params[p.key] = p.default;
    }
  }

  function sampleRandomParamsForSchema(schema) {
    const out = {};
    for (const p of schema.params) {
      const val = p.min + Math.random() * (p.max - p.min);
      out[p.key] = p.is_int ? Math.round(val) : Number(val.toFixed(2));
    }
    return out;
  }

  function randomizeParams() {
    const schema = currentSchema();
    if (!schema) return;
    state.params = sampleRandomParamsForSchema(schema);
  }

  let previewTimer = null;
  function schedulePreview(immediate = false) {
    if (previewTimer) clearTimeout(previewTimer);
    if (immediate) {
      refreshPreview();
    } else {
      previewTimer = setTimeout(refreshPreview, 45);
    }
  }

  function renderSliders() {
    const schema = currentSchema();
    if (!schema) return;
    el.familyDesc.textContent = schema.description;
    if (el.familyEquationText) {
      el.familyEquationText.textContent = schema.equation_template || schema.description || '—';
    }
    el.paramsContainer.innerHTML = '';

    for (const p of schema.params) {
      const wrap = document.createElement('div');
      wrap.className = 'slider-item';
      const val = state.params[p.key] ?? p.default;

      const top = document.createElement('div');
      top.className = 'slider-top';
      const lbl = document.createElement('span');
      lbl.textContent = p.label;
      const readout = document.createElement('span');
      readout.className = 'mono';
      readout.textContent = `${p.is_int ? Math.round(val) : Number(val).toFixed(2)}${p.unit || ''}`;
      top.append(lbl, readout);

      const range = document.createElement('input');
      range.type = 'range';
      range.min = String(p.min);
      range.max = String(p.max);
      range.step = String(p.step);
      range.value = String(val);
      range.addEventListener('input', () => {
        stopMorph();
        const num = p.is_int ? Math.round(Number(range.value)) : Number(range.value);
        state.params[p.key] = num;
        readout.textContent = `${p.is_int ? num : num.toFixed(2)}${p.unit || ''}`;
        schedulePreview();
      });

      wrap.append(top, range);
      el.paramsContainer.appendChild(wrap);
    }
  }

  function renderHarmonicsTable(epicycles) {
    if (!el.harmonicsTableBody) return;
    el.harmonicsTableBody.innerHTML = '';
    const items = Array.isArray(epicycles) ? epicycles : [];
    if (items.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 4;
      td.textContent = 'Sin armónicos activos';
      tr.appendChild(td);
      el.harmonicsTableBody.appendChild(tr);
      return;
    }
    const totalPow = items.reduce((acc, item) => acc + Number(item.amp || 0) ** 2, 0) || 1e-9;
    for (const item of items.slice(0, 6)) {
      const tr = document.createElement('tr');
      const kNum = Number(item.k || 0);
      const amp = Number(item.amp || 0);
      const phase = Number(item.phase || 0);
      const weightPct = ((amp * amp) / totalPow) * 100;

      const tdK = document.createElement('td');
      tdK.textContent = kNum > 0 ? `+${kNum}` : String(kNum);
      const tdAmp = document.createElement('td');
      tdAmp.textContent = amp.toFixed(4);
      const tdPct = document.createElement('td');
      tdPct.textContent = `${weightPct.toFixed(1)}%`;
      const tdPhase = document.createElement('td');
      tdPhase.textContent = `${phase >= 0 ? '+' : '−'}${Math.abs(phase).toFixed(2)} rad`;

      tr.append(tdK, tdAmp, tdPct, tdPhase);
      el.harmonicsTableBody.appendChild(tr);
    }
  }

  async function refreshPreview() {
    try {
      const data = await apiJson('/api/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ family_id: state.currentFamilyId, params: state.params }),
      });
      state.preview = data;
      el.livePngPreview.src = data.hd_image_b64 || data.image_b64;
      el.liveFormulaText.textContent = data.formula_str;
      el.energyBadge.textContent = `Energía: ${data.energy_pct}%`;
      renderHarmonicsTable(data.epicycles);
      if (!state.modelReady && Array.isArray(data.spectrum)) {
        drawSpectrumChart(data.spectrum, null);
      }

      if (state.modelReady && state.activeDatasetId && !state.morphRunning) {
        runInferencePreview();
      }
    } catch (err) {
      el.datasetStatusText.textContent = err.message;
    }
  }

  function drawLiveStage() {
    const canvas = el.liveCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const scale = w * 0.43;

    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(139, 149, 167, 0.12)';
    ctx.lineWidth = 1;
    for (const rFrac of [0.25, 0.5, 0.75]) {
      ctx.beginPath();
      ctx.arc(cx, cy, scale * rFrac * 1.15, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(cx, 12);
    ctx.lineTo(cx, h - 12);
    ctx.moveTo(12, cy);
    ctx.lineTo(w - 12, cy);
    ctx.stroke();

    const data = state.preview;
    if (data && Array.isArray(data.points) && data.points.length > 2) {
      const pts = data.points;
      ctx.save();
      ctx.beginPath();
      pts.forEach(([x, y], idx) => {
        const px = cx + x * scale;
        const py = cy + y * scale;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = 'rgba(45, 212, 191, 0.08)';
      ctx.fill();
      ctx.strokeStyle = '#2dd4bf';
      ctx.lineWidth = 2.4;
      ctx.stroke();
      ctx.restore();

      if (el.toggleEpicycles.checked && Array.isArray(data.epicycles)) {
        let curX = cx;
        let curY = cy;
        const epis = data.epicycles.slice(0, 22);
        for (let i = 0; i < epis.length; i++) {
          const ep = epis[i];
          const ang = ep.k * state.theta + ep.phase;
          const rad = ep.amp * scale;
          const nextX = curX + rad * Math.cos(ang);
          const nextY = curY + rad * Math.sin(ang);

          ctx.strokeStyle = i % 2 === 0 ? 'rgba(139, 149, 167, 0.24)' : 'rgba(45, 212, 191, 0.22)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(curX, curY, Math.max(0.5, rad), 0, Math.PI * 2);
          ctx.stroke();

          ctx.strokeStyle = 'rgba(241, 245, 249, 0.72)';
          ctx.lineWidth = i < 3 ? 1.6 : 0.9;
          ctx.beginPath();
          ctx.moveTo(curX, curY);
          ctx.lineTo(nextX, nextY);
          ctx.stroke();

          curX = nextX;
          curY = nextY;
        }
        ctx.fillStyle = '#f59e0b';
        ctx.beginPath();
        ctx.arc(curX, curY, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    state.theta = (state.theta + 0.022) % (Math.PI * 2);
    requestAnimationFrame(drawLiveStage);
  }

  function renderDrawPad() {
    const canvas = el.drawPadCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    if (state.drawnPoints.length === 0) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.55)';
      ctx.font = '11px Plus Jakarta Sans, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Arrastra aquí para dibujar tu figura', w / 2, h / 2 - 8);
      ctx.textAlign = 'left';
      return;
    }

    ctx.strokeStyle = '#2dd4bf';
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    state.drawnPoints.forEach(([x, y], idx) => {
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (!state.isDrawing && state.drawnPoints.length >= 6) {
      ctx.closePath();
    }
    ctx.stroke();
  }

  function syncInvertButtonState() {
    el.btnInvertDrawn.disabled = !(state.modelReady && state.drawnPoints.length >= 6);
    el.invertImageInput.disabled = !state.modelReady;
    el.lblInvertImage.classList.toggle('disabled-chip', !state.modelReady);
  }

  function initDrawPad() {
    const canvas = el.drawPadCanvas;
    const toLocalXY = (ev) => {
      const rect = canvas.getBoundingClientRect();
      return [
        ((ev.clientX - rect.left) / Math.max(1, rect.width)) * canvas.width,
        ((ev.clientY - rect.top) / Math.max(1, rect.height)) * canvas.height,
      ];
    };

    canvas.addEventListener('pointerdown', (ev) => {
      state.isDrawing = true;
      canvas.setPointerCapture(ev.pointerId);
      state.drawnPoints = [toLocalXY(ev)];
      renderDrawPad();
    });

    canvas.addEventListener('pointermove', (ev) => {
      if (!state.isDrawing) return;
      const pt = toLocalXY(ev);
      const last = state.drawnPoints[state.drawnPoints.length - 1];
      if (!last || Math.hypot(pt[0] - last[0], pt[1] - last[1]) >= 2.5) {
        state.drawnPoints.push(pt);
        renderDrawPad();
      }
    });

    const endStroke = () => {
      if (!state.isDrawing) return;
      state.isDrawing = false;
      renderDrawPad();
      syncInvertButtonState();
    };
    canvas.addEventListener('pointerup', endStroke);
    canvas.addEventListener('pointercancel', endStroke);
    renderDrawPad();
  }

  async function refreshDatasetList(selectId = null) {
    const data = await apiJson('/api/datasets');
    const items = data.datasets || [];
    el.datasetSelector.innerHTML = '';

    if (items.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Sin datasets aún';
      el.datasetSelector.appendChild(opt);
      state.activeDatasetId = '';
      state.modelReady = false;
      el.btnDownloadZip.disabled = true;
      el.btnInspectDataset.disabled = true;
      el.btnDeleteDataset.disabled = true;
      el.btnTrainModel.disabled = true;
      el.btnRunBenchmark.disabled = true;
      el.btnExportBundle.disabled = true;
      el.btnUnseenRandom.disabled = true;
      el.btnMorphToggle.disabled = true;
      el.tabDatasetDot?.classList.remove('is-ready');
      el.galleryGrid.innerHTML =
        '<div class="empty-well">Genera un lote paramétrico o guarda variaciones para poblar las muestras.</div>';
      el.datasetStatusText.textContent = 'Listo para generar muestras etiquetadas.';
      await checkTrainingState('');
      drawBenchmarkChart([]);
      return;
    }

    for (const ds of items) {
      const opt = document.createElement('option');
      opt.value = ds.dataset_id;
      opt.textContent = `${ds.dataset_id} (${ds.count} imgs)`;
      el.datasetSelector.appendChild(opt);
    }

    const chosen = selectId && items.some((d) => d.dataset_id === selectId) ? selectId : items[0].dataset_id;
    el.datasetSelector.value = chosen;
    await selectDataset(chosen);
  }

  async function selectDataset(datasetId) {
    stopMorph();
    if (!datasetId) return;
    state.activeDatasetId = datasetId;
    el.datasetIdInput.value = datasetId;
    el.btnDownloadZip.disabled = false;
    el.btnInspectDataset.disabled = false;
    el.btnDeleteDataset.disabled = false;
    el.btnTrainModel.disabled = false;
    el.tabDatasetDot?.classList.add('is-ready');

    const details = await apiJson(`/api/datasets/${encodeURIComponent(datasetId)}?limit=36`);
    const manifest = details.manifest;
    const samples = details.samples || [];
    el.btnRunBenchmark.disabled = Number(manifest.count || 0) < 20;

    if (state.families.some((f) => f.id === manifest.family_id) && state.currentFamilyId !== manifest.family_id) {
      state.currentFamilyId = manifest.family_id;
      renderFamilyOptions();
      resetParamsToDefault();
      state.morphA = null;
      state.morphB = null;
      updateMorphLabel();
      renderSliders();
      schedulePreview(true);
    }

    el.galleryGrid.innerHTML = '';
    for (const s of samples) {
      const card = document.createElement('div');
      card.className = 'gallery-item';
      const img = document.createElement('img');
      const fname = s.image_file.split('/').pop();
      img.src = `/api/datasets/${encodeURIComponent(datasetId)}/images/${encodeURIComponent(fname)}?t=${Date.now()}`;
      img.alt = s.sample_id;

      const entries = Object.entries(s.params || {}).slice(0, 2);
      const paramSymbols = new Map((manifest.param_schema || currentSchema()?.params || []).map((p) => [p.key, p.symbol || p.key.slice(0, 3)]));
      const cap = document.createElement('span');
      cap.textContent = entries
        .map(([k, v]) => `${paramSymbols.get(k) || k.slice(0, 3)}=${Number(v).toFixed(Number.isInteger(v) ? 0 : 1)}`)
        .join(' ');

      card.title = `${s.sample_id} · ${s.formula_str}`;
      card.addEventListener('click', () => {
        stopMorph();
        Object.assign(state.params, s.params);
        renderSliders();
        schedulePreview(true);
      });
      card.append(img, cap);
      el.galleryGrid.appendChild(card);
    }

    const imgSz = Number(manifest.image_size || 64);
    el.datasetStatusText.textContent = `Dataset '${datasetId}' listo (${manifest.count} imgs ${imgSz}×${imgSz} + CSV + NPZ).`;
    await Promise.all([checkTrainingState(datasetId), checkBenchmarkState(datasetId)]);
  }

  function drawLossChart(history, metrics = null) {
    const canvas = el.lossChart;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!history || history.length < 2) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px JetBrains Mono, monospace';
      if (metrics && metrics.val_point_error_px !== undefined) {
        ctx.fillText(
          `Checkpoint listo · Val ${metrics.val_point_error_px}px · IoU ${metrics.val_image_iou_pct}% (reentrena para historial)`,
          14,
          h / 2 + 4
        );
      } else {
        ctx.fillText('Curva de entrenamiento PyTorch (Train vs Validación)', 18, h / 2 + 4);
      }
      return;
    }

    const pad = 16;
    const vals = history.flatMap((r) => [r.train_loss, r.val_loss]);
    const maxV = Math.max(0.5, ...vals);

    const plotSeries = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      history.forEach((row, i) => {
        const x = pad + (i / Math.max(1, history.length - 1)) * (w - pad * 2);
        const y = h - pad - (row[key] / maxV) * (h - pad * 2);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    plotSeries('train_loss', '#2dd4bf');
    plotSeries('val_loss', '#f59e0b');

    ctx.font = '11px JetBrains Mono, monospace';
    ctx.fillStyle = '#2dd4bf';
    ctx.fillText(`Train: ${history[history.length - 1].train_loss.toFixed(3)}`, pad, 14);
    ctx.fillStyle = '#f59e0b';
    ctx.fillText(`Val: ${history[history.length - 1].val_loss.toFixed(3)}`, pad + 115, 14);
  }

  function drawBenchmarkChart(points) {
    const canvas = el.benchChart;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!points || points.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px JetBrains Mono, monospace';
      ctx.fillText('Escalamiento: Tamaño del dataset (N) → Error px e IoU %', 16, h / 2 + 4);
      return;
    }

    const padX = 88;
    const padTop = 20;
    const padBottom = 18;
    const plotH = Math.max(20, h - padTop - padBottom);
    const maxErr = Math.max(25, ...points.map((p) => p.val_point_error_px));

    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillStyle = '#2dd4bf';
    ctx.fillText('● IoU %', 10, 12);
    ctx.fillStyle = '#f59e0b';
    ctx.fillText('● Error px', 74, 12);

    // Línea de IoU (%) en teal
    ctx.strokeStyle = '#2dd4bf';
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((p, idx) => {
      const x = points.length === 1 ? w / 2 : padX + (idx / (points.length - 1)) * (w - padX * 2);
      const y = h - padBottom - (p.val_image_iou_pct / 100) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Línea de Error (px) en ámbar
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((p, idx) => {
      const x = points.length === 1 ? w / 2 : padX + (idx / (points.length - 1)) * (w - padX * 2);
      const y = h - padBottom - (p.val_point_error_px / maxErr) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.font = '10px JetBrains Mono, monospace';
    points.forEach((p, idx) => {
      const x = points.length === 1 ? w / 2 : padX + (idx / (points.length - 1)) * (w - padX * 2);
      const yErr = h - padBottom - (p.val_point_error_px / maxErr) * plotH;
      const yIou = h - padBottom - (p.val_image_iou_pct / 100) * plotH;
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath();
      ctx.arc(x, yErr, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#2dd4bf';
      ctx.beginPath();
      ctx.arc(x, yIou, 3.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#cbd5e1';
      ctx.textAlign = 'center';
      ctx.fillText(`N=${p.train_samples}: ${p.val_point_error_px}px / ${Math.round(p.val_image_iou_pct)}%`, x, h - 4);
    });
    ctx.textAlign = 'left';
  }

  function drawSpectrumChart(gtSpectrum, aiSpectrum) {
    state.lastGtSpectrum = gtSpectrum;
    state.lastAiSpectrum = aiSpectrum;
    const canvas = el.spectrumChart;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!gtSpectrum || gtSpectrum.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px JetBrains Mono, monospace';
      ctx.fillText('Espectro de frecuencias |cₖ| aparecerá al evaluar la curva.', 16, h / 2 + 4);
      return;
    }

    const n = gtSpectrum.length;
    const maxAmp = Math.max(
      0.08,
      ...gtSpectrum.map((d) => d.amp),
      ...((aiSpectrum || []).map((d) => d.amp)),
    );
    const padL = 24;
    const padR = 16;
    const padB = 18;
    const padT = 10;
    const groupW = (w - padL - padR) / n;
    const barW = aiSpectrum ? Math.max(6, groupW * 0.34) : Math.max(8, groupW * 0.56);

    ctx.font = '10px JetBrains Mono, monospace';
    for (let i = 0; i < n; i++) {
      const gx = padL + i * groupW + groupW * 0.14;
      const gtH = (gtSpectrum[i].amp / maxAmp) * (h - padT - padB);
      ctx.fillStyle = 'rgba(45, 212, 191, 0.88)';
      ctx.fillRect(gx, h - padB - gtH, barW, Math.max(1, gtH));

      if (aiSpectrum && aiSpectrum[i]) {
        const aiH = (aiSpectrum[i].amp / maxAmp) * (h - padT - padB);
        ctx.fillStyle = 'rgba(245, 158, 11, 0.9)';
        ctx.fillRect(gx + barW + 2, h - padB - aiH, barW, Math.max(1, aiH));
      }

      ctx.fillStyle = '#8b95a7';
      ctx.textAlign = 'center';
      ctx.fillText(`k${gtSpectrum[i].k}`, gx + barW, h - 4);
    }
    ctx.textAlign = 'left';
  }

  async function checkTrainingState(datasetId) {
    if (state.trainPollTimer) {
      clearTimeout(state.trainPollTimer);
      state.trainPollTimer = null;
    }
    if (!datasetId) {
      state.lastLossHistory = [];
      state.lastLossMetrics = null;
      state.lastPredBundle = null;
      drawLossChart([]);
      el.tabModelDot?.classList.remove('is-ready', 'is-busy');
      el.btnGoToEval?.classList.add('hidden');
      el.evalEmptyCallout?.classList.remove('hidden');
      el.trainStatusBadge.className = 'metric-tag';
      el.trainStatusBadge.textContent = 'Sin modelo entrenado';
      el.trainErrorBadge.textContent = 'Error val: — px';
      el.trainIouBadge.textContent = 'IoU val: — %';
      el.aiImageOut.src = BLANK_PIXEL;
      el.gtImageOut.src = BLANK_PIXEL;
      drawContourCanvas(el.aiPointsCanvas, []);
      drawContourCanvas(el.gtPointsCanvas, []);
      drawContourCanvas(el.overlayCanvas, []);
      el.inferErrStat.textContent = '— px';
      el.inferIouStat.textContent = '— %';
      syncInvertButtonState();
      return;
    }

    const st = await apiJson(`/api/train/${encodeURIComponent(datasetId)}`);
    if (datasetId !== state.activeDatasetId) return;
    state.lastLossHistory = st.history || [];
    state.lastLossMetrics = st.metrics || null;
    drawLossChart(st.history, st.metrics);

    if (st.status === 'running') {
      el.tabModelDot?.classList.remove('is-ready');
      el.tabModelDot?.classList.add('is-busy');
      el.btnGoToEval?.classList.add('hidden');
      el.evalEmptyCallout?.classList.remove('hidden');
      el.trainStatusBadge.className = 'metric-tag badge-cyan';
      el.trainStatusBadge.textContent = `Entrenando ${st.current_epoch}/${st.epochs} (${st.elapsed_sec}s)`;
      el.btnTrainModel.disabled = true;
      state.modelReady = false;
      el.btnUnseenRandom.disabled = true;
      el.btnSavePosterPng.disabled = true;
      el.btnExportBundle.disabled = true;
      el.btnMorphToggle.disabled = true;
      el.morphSlider.disabled = true;
      syncInvertButtonState();
      state.trainPollTimer = setTimeout(() => checkTrainingState(datasetId), 380);
      return;
    }

    el.btnTrainModel.disabled = !state.activeDatasetId;

    if (st.status === 'completed' || st.model_ready) {
      state.modelReady = true;
      el.btnUnseenRandom.disabled = false;
      el.btnSavePosterPng.disabled = false;
      el.btnExportBundle.disabled = false;
      el.btnMorphToggle.disabled = false;
      el.morphSlider.disabled = false;
      syncInvertButtonState();
      el.tabModelDot?.classList.remove('is-busy');
      el.tabModelDot?.classList.add('is-ready');
      el.btnGoToEval?.classList.remove('hidden');
      el.evalEmptyCallout?.classList.add('hidden');
      el.trainStatusBadge.className = 'metric-tag badge-ok';
      el.trainStatusBadge.textContent = `Entrenado (${(st.metrics.device || 'cpu').toUpperCase()} · ${st.metrics.elapsed_sec || st.elapsed_sec}s)`;
      el.trainErrorBadge.textContent = `Error val: ${st.metrics.val_point_error_px ?? '—'} px`;
      el.trainIouBadge.textContent = `IoU val: ${st.metrics.val_image_iou_pct ?? '—'} %`;
      runInferencePreview();
    } else if (st.status === 'error') {
      state.modelReady = false;
      el.btnUnseenRandom.disabled = true;
      el.btnSavePosterPng.disabled = true;
      el.btnExportBundle.disabled = true;
      el.btnMorphToggle.disabled = true;
      el.morphSlider.disabled = true;
      syncInvertButtonState();
      el.tabModelDot?.classList.remove('is-ready', 'is-busy');
      el.btnGoToEval?.classList.add('hidden');
      el.evalEmptyCallout?.classList.remove('hidden');
      el.trainStatusBadge.className = 'metric-tag';
      el.trainStatusBadge.textContent = `Error: ${st.error}`;
    } else {
      state.modelReady = false;
      el.btnUnseenRandom.disabled = true;
      el.btnSavePosterPng.disabled = true;
      el.btnExportBundle.disabled = true;
      el.btnMorphToggle.disabled = true;
      el.morphSlider.disabled = true;
      syncInvertButtonState();
      el.tabModelDot?.classList.remove('is-ready', 'is-busy');
      el.btnGoToEval?.classList.add('hidden');
      el.evalEmptyCallout?.classList.remove('hidden');
      el.trainStatusBadge.className = 'metric-tag';
      el.trainStatusBadge.textContent = 'Sin modelo entrenado';
      el.trainErrorBadge.textContent = 'Error val: — px';
      el.trainIouBadge.textContent = 'IoU val: — %';
      state.lastPredBundle = null;
      el.aiImageOut.src = BLANK_PIXEL;
      el.gtImageOut.src = BLANK_PIXEL;
      drawContourCanvas(el.aiPointsCanvas, []);
      drawContourCanvas(el.gtPointsCanvas, []);
      drawContourCanvas(el.overlayCanvas, []);
      el.inferErrStat.textContent = '— px';
      el.inferIouStat.textContent = '— %';
    }
  }

  async function checkBenchmarkState(datasetId) {
    if (state.benchPollTimer) {
      clearTimeout(state.benchPollTimer);
      state.benchPollTimer = null;
    }
    if (!datasetId) {
      state.lastBenchPoints = [];
      drawBenchmarkChart([]);
      return;
    }
    try {
      const bst = await apiJson(`/api/benchmark/${encodeURIComponent(datasetId)}`);
      if (datasetId !== state.activeDatasetId) return;
      state.lastBenchPoints = bst.points || [];
      drawBenchmarkChart(bst.points);
      if (bst.status === 'running') {
        el.btnRunBenchmark.disabled = true;
        el.benchStatusText.textContent = `Benchmark paso ${bst.current_step}/${bst.total_steps} (${bst.elapsed_sec}s)...`;
        state.benchPollTimer = setTimeout(() => checkBenchmarkState(datasetId), 480);
        return;
      }
      el.btnRunBenchmark.disabled = !state.activeDatasetId;
      if (bst.status === 'completed' && bst.points.length > 0) {
        const first = bst.points[0];
        const last = bst.points[bst.points.length - 1];
        el.benchStatusText.textContent = `Escalamiento listo (${bst.elapsed_sec}s): N=${first.train_samples} (${first.val_point_error_px}px) → N=${last.train_samples} (${last.val_point_error_px}px, IoU ${last.val_image_iou_pct}%).`;
      } else if (bst.status === 'error') {
        el.benchStatusText.textContent = `Error en benchmark: ${bst.error}`;
      } else {
        el.benchStatusText.textContent = 'Compara error de validación usando 25%, 60% y 100% de las muestras generadas.';
      }
    } catch {
      // Ignorar si cambia el dataset durante el sondeo
    }
  }

  function drawContourCanvas(canvas, ptsList) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const scale = w * 0.43;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, 8);
    ctx.lineTo(cx, h - 8);
    ctx.moveTo(8, cy);
    ctx.lineTo(w - 8, cy);
    ctx.stroke();

    for (const item of ptsList) {
      const { pts, color, dashed } = item;
      if (!pts || pts.length < 3) continue;
      ctx.save();
      if (dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      pts.forEach(([x, y], idx) => {
        const px = cx + x * scale;
        const py = cy + y * scale;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.3;
      ctx.stroke();
      ctx.restore();
    }
  }

  function refreshEvalImages() {
    const useCnn = state.evalImageMode === 'cnn';
    el.btnEvalModeHd?.classList.toggle('active', !useCnn);
    el.btnEvalModeCnn?.classList.toggle('active', useCnn);
    el.aiImageOut.classList.toggle('is-pixelated', useCnn);
    el.gtImageOut.classList.toggle('is-pixelated', useCnn);
    if (el.aiImgLabel) el.aiImgLabel.textContent = useCnn ? 'CNN 64×64' : 'IA HD 256×256';
    if (el.gtImgLabel) el.gtImgLabel.textContent = useCnn ? 'Exacta 64×64' : 'Exacta 256×256';
    const data = state.lastPredBundle;
    if (!data) return;
    el.aiImageOut.src = useCnn ? data.ai_image_b64 : (data.ai_hd_image_b64 || data.ai_image_b64);
    el.gtImageOut.src = useCnn ? data.gt_image_b64 : (data.gt_hd_image_b64 || data.gt_image_b64);
  }

  function applyPredictionBundle(data) {
    state.lastPredBundle = data;
    refreshEvalImages();
    drawContourCanvas(el.aiPointsCanvas, [{ pts: data.ai_points, color: '#f59e0b' }]);
    drawContourCanvas(el.gtPointsCanvas, [{ pts: data.gt_points, color: '#2dd4bf' }]);
    drawContourCanvas(el.overlayCanvas, [
      { pts: data.gt_points, color: '#2dd4bf', dashed: false },
      { pts: data.ai_points, color: '#f59e0b', dashed: true },
    ]);
    el.inferErrStat.textContent = `${data.comparison.point_error_px_256} px`;
    el.inferIouStat.textContent = `${data.comparison.image_iou_pct} %`;
    drawSpectrumChart(data.gt_spectrum, data.ai_spectrum);
  }

  function renderLatentPad() {
    const canvas = el.latentPadCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const [z1, z2] = state.latentVec;
    const px = ((z1 + 2.0) / 4.0) * w;
    const py = ((-z2 + 2.0) / 4.0) * h;

    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    el.latent2dVal.textContent = `${z1.toFixed(1)}, ${z2.toFixed(1)}`;
  }

  function initLatentPad() {
    const canvas = el.latentPadCanvas;
    const updateFromEvent = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(1, rect.height)));
      state.latentVec = [Number((nx * 4.0 - 2.0).toFixed(2)), Number(((1.0 - ny) * 4.0 - 2.0).toFixed(2))];
      renderLatentPad();
      if (state.modelReady && !state.morphRunning) runInferencePreview();
    };
    canvas.addEventListener('pointerdown', (ev) => {
      state.latentDragging = true;
      canvas.setPointerCapture(ev.pointerId);
      updateFromEvent(ev);
    });
    canvas.addEventListener('pointermove', (ev) => {
      if (state.latentDragging) updateFromEvent(ev);
    });
    const endDrag = () => {
      state.latentDragging = false;
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    renderLatentPad();
  }

  function activeLatentVecPayload() {
    return Math.abs(state.latentVec[0]) > 1e-3 || Math.abs(state.latentVec[1]) > 1e-3 ? state.latentVec : null;
  }

  async function runInferencePreview() {
    if (!state.modelReady || !state.activeDatasetId) return;
    if (state.predictBusy) {
      state.predictQueued = true;
      return;
    }
    state.predictBusy = true;
    try {
      const data = await apiJson('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: state.activeDatasetId,
          params: state.params,
          latent_noise_std: Number(el.latentNoiseInput.value || 0),
          seed: Math.floor(Math.random() * 9999),
          latent_vec: activeLatentVecPayload(),
        }),
      });
      applyPredictionBundle(data);
    } catch {
      // Silenciar si cambia de familia o dataset durante polling
    } finally {
      state.predictBusy = false;
      if (state.predictQueued) {
        state.predictQueued = false;
        runInferencePreview();
      }
    }
  }

  function updateMorphLabel() {
    if (state.morphRunning) return;
    if (state.morphA && state.morphB) el.morphStatusText.textContent = 'A y B listos';
    else if (state.morphA) el.morphStatusText.textContent = 'A fijado';
    else if (state.morphB) el.morphStatusText.textContent = 'B fijado';
    else el.morphStatusText.textContent = 'A/B libre';
  }

  function stopMorph() {
    if (!state.morphRunning) return;
    state.morphRunning = false;
    if (state.morphTimer) {
      clearTimeout(state.morphTimer);
      state.morphTimer = null;
    }
    el.btnMorphToggle.textContent = '▶ Morph';
    updateMorphLabel();
  }

  function ensureMorphEndpoints() {
    const schema = currentSchema();
    if (!state.morphA) state.morphA = { ...state.params };
    if (!state.morphB && schema) state.morphB = sampleRandomParamsForSchema(schema);
    return schema;
  }

  async function applyMorphAt(t) {
    const schema = ensureMorphEndpoints();
    if (!schema || !state.modelReady || !state.activeDatasetId) return;
    const interp = {};
    for (const p of schema.params) {
      const a = Number(state.morphA[p.key] ?? p.default);
      const b = Number(state.morphB[p.key] ?? p.default);
      const v = a + (b - a) * t;
      interp[p.key] = p.is_int ? Math.round(v) : Number(v.toFixed(3));
    }
    state.params = interp;
    renderSliders();
    el.morphSlider.value = t.toFixed(2);
    el.morphStatusText.textContent = `t=${t.toFixed(2)}`;

    const [prevRes, predRes] = await Promise.all([
      apiJson('/api/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ family_id: state.currentFamilyId, params: state.params }),
      }),
      apiJson('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: state.activeDatasetId,
          params: state.params,
          latent_noise_std: Number(el.latentNoiseInput.value || 0),
          seed: 42,
          latent_vec: activeLatentVecPayload(),
        }),
      }),
    ]);
    state.preview = prevRes;
    el.livePngPreview.src = prevRes.hd_image_b64 || prevRes.image_b64;
    el.liveFormulaText.textContent = prevRes.formula_str;
    el.energyBadge.textContent = `Energía: ${prevRes.energy_pct}%`;
    applyPredictionBundle(predRes);
  }

  async function stepMorphLoop() {
    if (!state.morphRunning || !state.modelReady || !state.activeDatasetId) {
      stopMorph();
      return;
    }
    // Onda triangular suave 0 -> 1 -> 0
    const phase = (state.morphStep % 40) / 20.0;
    const t = phase <= 1.0 ? phase : 2.0 - phase;
    state.morphStep += 1;

    try {
      await applyMorphAt(t);
    } catch {
      stopMorph();
      return;
    }

    if (state.morphRunning) {
      state.morphTimer = setTimeout(stepMorphLoop, 110);
    }
  }

  async function uploadContourFile(file) {
    stopMorph();
    state.lastUploadedFile = file;
    el.btnReprocessUpload.classList.remove('hidden');
    const fd = new FormData();
    fd.append('file', file);
    fd.append('label', file.name.replace(/\.[^.]+$/, ''));
    fd.append('mode', el.chkUploadAdaptive.checked ? 'adaptive' : 'auto');
    fd.append('invert', el.chkUploadInvert.checked ? 'true' : 'false');
    el.datasetStatusText.textContent = 'Extrayendo contorno FFT de tu imagen...';
    const res = await apiJson('/api/upload-image', { method: 'POST', body: fd });
    const famData = await apiJson('/api/families');
    state.families = famData.families;
    state.currentFamilyId = res.family_id;
    renderFamilyOptions();
    resetParamsToDefault();
    renderSliders();
    el.datasetIdInput.value = `${res.family_id}_ds`;
    schedulePreview(true);
    el.datasetStatusText.textContent = `Contorno FFT extraído y guardado de '${file.name}'.`;
  }

  function switchTab(tabName) {
    if (!tabName) return;
    state.activeTab = tabName;
    for (const btn of el.tabBtns) {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
    for (const pane of el.tabPanes) {
      pane.classList.toggle('hidden', pane.dataset.tabPane !== tabName);
    }
    if (tabName === 'train') {
      drawLossChart(state.lastLossHistory, state.lastLossMetrics);
      drawBenchmarkChart(state.lastBenchPoints);
    } else if (tabName === 'eval') {
      renderLatentPad();
      drawSpectrumChart(state.lastGtSpectrum, state.lastAiSpectrum);
      if (state.modelReady && state.activeDatasetId && !state.morphRunning) {
        runInferencePreview();
      }
    }
  }

  async function applyInversionResult(res, labelPrefix) {
    Object.assign(state.params, res.estimated_params);
    renderSliders();
    applyPredictionBundle(res);
    const prev = await apiJson('/api/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ family_id: state.currentFamilyId, params: state.params }),
    });
    state.preview = prev;
    el.livePngPreview.src = prev.hd_image_b64 || prev.image_b64;
    el.liveFormulaText.textContent = prev.formula_str;
    el.energyBadge.textContent = `Energía: ${prev.energy_pct}%`;
    renderHarmonicsTable(prev.epicycles);
    const summary = Object.entries(res.estimated_params).slice(0, 4).map(([k, v]) => `${k}=${v}`).join(', ');
    el.invertEstimateNote.textContent = `${labelPrefix}: ${summary}`;
    switchTab('eval');
  }

  async function triggerDemoBootstrap(triggerBtn) {
    stopMorph();
    if (triggerBtn) triggerBtn.disabled = true;
    el.datasetStatusText.textContent = 'Preparando demo oficial (320 muestras + PyTorch MPS)...';
    try {
      const res = await apiJson('/api/demo/bootstrap', { method: 'POST' });
      await refreshDatasetList(res.dataset_id);
      switchTab('eval');
    } catch (err) {
      el.datasetStatusText.textContent = err.message;
    } finally {
      if (triggerBtn) triggerBtn.disabled = false;
    }
  }

  function bindEvents() {
    for (const btn of el.tabBtns) {
      btn.addEventListener('click', () => {
        switchTab(btn.dataset.tab);
      });
    }

    el.btnGoToEval?.addEventListener('click', () => switchTab('eval'));
    el.btnEvalGoTrain?.addEventListener('click', () => switchTab('train'));
    el.btnOpenDrawFromEval?.addEventListener('click', () => {
      el.drawPadBox.classList.remove('hidden');
      renderDrawPad();
    });
    el.btnEvalModeHd?.addEventListener('click', () => {
      state.evalImageMode = 'hd';
      refreshEvalImages();
    });
    el.btnEvalModeCnn?.addEventListener('click', () => {
      state.evalImageMode = 'cnn';
      refreshEvalImages();
    });
    el.btnEvalDemo?.addEventListener('click', () => triggerDemoBootstrap(el.btnEvalDemo));
    el.btnDemoBootstrap.addEventListener('click', () => triggerDemoBootstrap(el.btnDemoBootstrap));

    el.familySelect.addEventListener('change', () => {
      stopMorph();
      state.currentFamilyId = el.familySelect.value;
      renderFamilyOptions();
      resetParamsToDefault();
      state.morphA = null;
      state.morphB = null;
      updateMorphLabel();
      renderSliders();
      schedulePreview(true);
      el.datasetIdInput.value = `${state.currentFamilyId}_ds`;
    });

    el.btnDeleteCustom.addEventListener('click', async () => {
      if (!String(state.currentFamilyId || '').startsWith('custom_')) return;
      try {
        await apiJson(`/api/custom-contours/${encodeURIComponent(state.currentFamilyId)}`, { method: 'DELETE' });
        const famData = await apiJson('/api/families');
        state.families = famData.families || [];
        state.currentFamilyId = state.families[0]?.id || 'rosa_polar';
        renderFamilyOptions();
        resetParamsToDefault();
        renderSliders();
        schedulePreview(true);
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
      }
    });

    el.btnToggleDrawPad.addEventListener('click', () => {
      el.drawPadBox.classList.toggle('hidden');
      renderDrawPad();
    });

    el.btnClearDrawPad.addEventListener('click', () => {
      state.drawnPoints = [];
      renderDrawPad();
      syncInvertButtonState();
    });

    el.btnSaveDrawnContour.addEventListener('click', async () => {
      if (state.drawnPoints.length < 6) {
        el.datasetStatusText.textContent = 'Dibuja un contorno cerrado en el panel antes de guardarlo.';
        return;
      }
      try {
        const res = await apiJson('/api/upload-points', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ points: state.drawnPoints, label: 'Trazo Libre' }),
        });
        const famData = await apiJson('/api/families');
        state.families = famData.families;
        state.currentFamilyId = res.family_id;
        renderFamilyOptions();
        resetParamsToDefault();
        renderSliders();
        el.datasetIdInput.value = `${res.family_id}_ds`;
        schedulePreview(true);
        el.datasetStatusText.textContent = `Trazo convertido en familia FFT '${res.family_id}'.`;
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
      }
    });

    el.btnInvertDrawn.addEventListener('click', async () => {
      if (!state.modelReady || !state.activeDatasetId || state.drawnPoints.length < 6) return;
      stopMorph();
      el.invertEstimateNote.textContent = 'Estimando parámetros desde el dibujo...';
      try {
        const res = await apiJson('/api/invert', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dataset_id: state.activeDatasetId, points: state.drawnPoints }),
        });
        await applyInversionResult(res, 'Parámetros estimados por IA');
      } catch (err) {
        el.invertEstimateNote.textContent = err.message;
      }
    });

    el.btnResetParams.addEventListener('click', () => {
      stopMorph();
      resetParamsToDefault();
      renderSliders();
      schedulePreview(true);
    });

    el.btnRandomParams.addEventListener('click', () => {
      stopMorph();
      randomizeParams();
      renderSliders();
      schedulePreview(true);
    });

    el.imageUploadInput.addEventListener('change', async () => {
      const file = el.imageUploadInput.files?.[0];
      if (!file) return;
      try {
        await uploadContourFile(file);
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
      } finally {
        el.imageUploadInput.value = '';
      }
    });

    el.btnReprocessUpload.addEventListener('click', async () => {
      if (!state.lastUploadedFile) return;
      try {
        await uploadContourFile(state.lastUploadedFile);
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
      }
    });

    el.btnInspectDataset.addEventListener('click', async () => {
      if (!state.activeDatasetId) return;
      try {
        const info = await apiJson(`/api/datasets/${encodeURIComponent(state.activeDatasetId)}/inspect?limit=12`);
        el.inspectorTensors.innerHTML = '';
        for (const [k, meta] of Object.entries(info.tensors || {})) {
          const b = document.createElement('span');
          b.className = 'metric-tag tag-teal';
          b.textContent = `${k}: [${meta.shape.join('×')}] ${meta.dtype}`;
          el.inspectorTensors.appendChild(b);
        }
        const thead = el.inspectorTable.querySelector('thead');
        const tbody = el.inspectorTable.querySelector('tbody');
        thead.innerHTML = '';
        tbody.innerHTML = '';
        const htr = document.createElement('tr');
        for (const col of info.csv_headers || []) {
          const th = document.createElement('th');
          th.textContent = col;
          htr.appendChild(th);
        }
        thead.appendChild(htr);
        for (const row of info.csv_rows || []) {
          const tr = document.createElement('tr');
          for (const col of info.csv_headers || []) {
            const td = document.createElement('td');
            td.textContent = String(row[col] ?? '');
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
        }
        el.inspectorModal.classList.remove('hidden');
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
      }
    });

    el.btnCloseInspector.addEventListener('click', () => {
      el.inspectorModal.classList.add('hidden');
    });
    el.inspectorModal.addEventListener('click', (ev) => {
      if (ev.target === el.inspectorModal) el.inspectorModal.classList.add('hidden');
    });

    el.btnResetLatent.addEventListener('click', () => {
      state.latentVec = [0, 0];
      renderLatentPad();
      if (state.modelReady && !state.morphRunning) runInferencePreview();
    });

    el.btnAppendSample.addEventListener('click', async () => {
      const dsId = (el.datasetIdInput.value || '').trim() || `${state.currentFamilyId}_manual`;
      try {
        const res = await apiJson('/api/datasets/append', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dataset_id: dsId,
            family_id: state.currentFamilyId,
            params: state.params,
          }),
        });
        await refreshDatasetList(res.manifest.dataset_id);
        if (el.railAppendNote) {
          el.railAppendNote.textContent = `Guardada en '${res.manifest.dataset_id}' (${res.manifest.count} muestras).`;
          el.railAppendNote.classList.remove('hidden');
        }
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
        if (el.railAppendNote) {
          el.railAppendNote.textContent = err.message;
          el.railAppendNote.classList.remove('hidden');
        }
      }
    });

    el.btnGenerateDataset.addEventListener('click', async () => {
      stopMorph();
      const dsId = (el.datasetIdInput.value || '').trim() || `${state.currentFamilyId}_batch`;
      const count = Number(el.sampleCountInput.value || 240);
      const imageSize = Number(el.datasetImageSizeSelect?.value || 256);
      el.btnGenerateDataset.disabled = true;
      el.datasetStatusText.textContent = `Generando ${count} imgs (${imageSize}×${imageSize}) y vectores...`;
      try {
        const res = await apiJson('/api/datasets/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            family_id: state.currentFamilyId,
            count,
            dataset_id: dsId,
            image_size: imageSize,
            seed: Math.floor(Math.random() * 99999),
          }),
        });
        await refreshDatasetList(res.manifest.dataset_id);
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
      } finally {
        el.btnGenerateDataset.disabled = false;
      }
    });

    el.datasetSelector.addEventListener('change', () => {
      selectDataset(el.datasetSelector.value);
    });

    el.btnDeleteDataset.addEventListener('click', async () => {
      if (!state.activeDatasetId) return;
      stopMorph();
      try {
        await apiJson(`/api/datasets/${encodeURIComponent(state.activeDatasetId)}`, { method: 'DELETE' });
        await refreshDatasetList();
      } catch (err) {
        el.datasetStatusText.textContent = err.message;
      }
    });

    el.btnDownloadZip.addEventListener('click', () => {
      if (!state.activeDatasetId) return;
      window.location.href = `/api/datasets/${encodeURIComponent(state.activeDatasetId)}/zip`;
    });

    el.btnExportBundle.addEventListener('click', () => {
      if (!state.activeDatasetId || !state.modelReady) return;
      window.location.href = `/api/train/${encodeURIComponent(state.activeDatasetId)}/export`;
    });

    el.btnTrainModel.addEventListener('click', async () => {
      if (!state.activeDatasetId) return;
      stopMorph();
      const epochs = Number(el.epochsInput.value || 80);
      try {
        await apiJson('/api/train', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dataset_id: state.activeDatasetId, epochs, batch_size: 32, lr: 0.003 }),
        });
        await checkTrainingState(state.activeDatasetId);
      } catch (err) {
        el.trainStatusBadge.className = 'badge badge-muted';
        el.trainStatusBadge.textContent = `Error: ${err.message}`;
      }
    });

    el.btnRunBenchmark.addEventListener('click', async () => {
      if (!state.activeDatasetId) return;
      try {
        await apiJson('/api/benchmark', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dataset_id: state.activeDatasetId, epochs: 45, seed: 42 }),
        });
        await checkBenchmarkState(state.activeDatasetId);
      } catch (err) {
        el.benchStatusText.textContent = err.message;
      }
    });

    el.btnSetA.addEventListener('click', () => {
      state.morphA = { ...state.params };
      updateMorphLabel();
    });

    el.btnSetB.addEventListener('click', () => {
      state.morphB = { ...state.params };
      updateMorphLabel();
    });

    el.btnMorphToggle.addEventListener('click', () => {
      if (!state.modelReady || !state.activeDatasetId) return;
      if (state.morphRunning) {
        stopMorph();
        return;
      }
      ensureMorphEndpoints();
      state.morphRunning = true;
      state.morphStep = 0;
      el.btnMorphToggle.textContent = '⏸ Pausa';
      stepMorphLoop();
    });

    let morphScrubBusy = false;
    el.morphSlider.addEventListener('input', async () => {
      if (!state.modelReady || !state.activeDatasetId) return;
      stopMorph();
      const t = Number(el.morphSlider.value || 0);
      if (morphScrubBusy) return;
      morphScrubBusy = true;
      try {
        await applyMorphAt(t);
      } finally {
        morphScrubBusy = false;
      }
    });

    el.invertImageInput.addEventListener('change', async () => {
      const file = el.invertImageInput.files?.[0];
      if (!file || !state.modelReady || !state.activeDatasetId) return;
      stopMorph();
      const fd = new FormData();
      fd.append('dataset_id', state.activeDatasetId);
      fd.append('file', file);
      fd.append('mode', el.chkUploadAdaptive.checked ? 'adaptive' : 'auto');
      fd.append('invert', el.chkUploadInvert.checked ? 'true' : 'false');
      el.invertEstimateNote.textContent = `Estimando parámetros desde '${file.name}'...`;
      try {
        const res = await apiJson('/api/invert-image', { method: 'POST', body: fd });
        await applyInversionResult(res, `Desde PNG (${file.name})`);
      } catch (err) {
        el.invertEstimateNote.textContent = err.message;
      } finally {
        el.invertImageInput.value = '';
      }
    });

    el.btnSavePosterPng.addEventListener('click', () => {
      if (!state.modelReady) return;
      const out = document.createElement('canvas');
      out.width = 1200;
      out.height = 640;
      const ctx = out.getContext('2d');
      ctx.fillStyle = '#090b10';
      ctx.fillRect(0, 0, 1200, 640);

      ctx.fillStyle = '#2dd4bf';
      ctx.font = 'bold 13px JetBrains Mono, monospace';
      ctx.fillText('FOURIER AI LAB · SÍNTESIS NEURO-ESPECTRAL PYTORCH VS FOURIER EXACTO', 36, 40);
      ctx.fillStyle = '#f1f5f9';
      ctx.font = 'bold 26px Plus Jakarta Sans, sans-serif';
      ctx.fillText(`Dataset: ${state.activeDatasetId}  (${state.currentFamilyId})`, 36, 74);
      ctx.fillStyle = '#8b95a7';
      ctx.font = '14px JetBrains Mono, monospace';
      ctx.fillText(el.liveFormulaText.textContent.slice(0, 110), 36, 102);

      const panels = [
        { title: 'IA Generativa (PyTorch)', color: '#f59e0b', canvas: el.aiPointsCanvas, img: el.aiImageOut, x: 36 },
        { title: 'Fórmula Exacta (Fourier)', color: '#2dd4bf', canvas: el.gtPointsCanvas, img: el.gtImageOut, x: 422 },
        { title: 'Superposición & Métricas', color: '#22c55e', canvas: el.overlayCanvas, img: null, x: 808 },
      ];
      for (const p of panels) {
        ctx.fillStyle = '#11141c';
        ctx.strokeStyle = '#252b3b';
        ctx.lineWidth = 1.5;
        ctx.fillRect(p.x, 124, 356, 300);
        ctx.strokeRect(p.x, 124, 356, 300);
        ctx.fillStyle = p.color;
        ctx.font = 'bold 14px JetBrains Mono, monospace';
        ctx.fillText(p.title, p.x + 16, 152);
        ctx.drawImage(p.canvas, p.x + 16, 172, 210, 210);
        if (p.img) {
          ctx.imageSmoothingEnabled = state.evalImageMode !== 'cnn';
          ctx.drawImage(p.img, p.x + 240, 206, 96, 96);
          ctx.imageSmoothingEnabled = true;
        } else {
          ctx.fillStyle = '#8b95a7';
          ctx.font = '12px Plus Jakarta Sans, sans-serif';
          ctx.fillText('Error contorno:', p.x + 240, 218);
          ctx.fillStyle = '#f1f5f9';
          ctx.font = 'bold 26px JetBrains Mono, monospace';
          ctx.fillText(el.inferErrStat.textContent, p.x + 240, 248);
          ctx.fillStyle = '#8b95a7';
          ctx.font = '12px Plus Jakarta Sans, sans-serif';
          ctx.fillText('Similitud IoU:', p.x + 240, 294);
          ctx.fillStyle = '#2dd4bf';
          ctx.font = 'bold 26px JetBrains Mono, monospace';
          ctx.fillText(el.inferIouStat.textContent, p.x + 240, 324);
        }
      }

      ctx.fillStyle = '#2dd4bf';
      ctx.font = 'bold 13px JetBrains Mono, monospace';
      ctx.fillText('ESPECTRO ARMÓNICO |cₖ| (k=1..16): FOURIER EXACTO (TEAL) VS IA PYTORCH (ÁMBAR)', 36, 456);
      ctx.drawImage(el.spectrumChart, 36, 470, 1128, 134);

      const link = document.createElement('a');
      link.download = `lamina_${state.activeDatasetId || 'fourier_ai'}.png`;
      link.href = out.toDataURL('image/png');
      link.click();
    });

    el.btnUnseenRandom.addEventListener('click', () => {
      stopMorph();
      el.invertEstimateNote.textContent = '';
      randomizeParams();
      renderSliders();
      schedulePreview(true);
    });

    el.latentNoiseInput.addEventListener('input', () => {
      el.latentNoiseVal.textContent = Number(el.latentNoiseInput.value).toFixed(2);
      if (state.modelReady && !state.morphRunning) runInferencePreview();
    });
  }

  async function init() {
    const famData = await apiJson('/api/families');
    state.families = famData.families || [];
    state.currentFamilyId = state.families[0]?.id || 'rosa_polar';
    renderFamilyOptions();
    resetParamsToDefault();
    renderSliders();
    initDrawPad();
    initLatentPad();
    el.datasetIdInput.value = `${state.currentFamilyId}_ds`;
    bindEvents();
    drawLossChart([]);
    drawBenchmarkChart([]);
    drawSpectrumChart(null, null);
    await refreshPreview();
    await refreshDatasetList();
    requestAnimationFrame(drawLiveStage);
  }

  init().catch((err) => {
    el.datasetStatusText.textContent = `Error inicializando laboratorio: ${err.message}`;
  });
})();
