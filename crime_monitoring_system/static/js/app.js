/* ═══════════════════════════════════════════════════════════
   CMS Frontend — app.js
   Hash-based SPA router + Socket.IO + full backend API wiring
═══════════════════════════════════════════════════════════ */

'use strict';

// ─── Global Fetch Interceptor for Auth ──────────────────────
const originalFetch = window.fetch;
window.fetch = async function () {
    const response = await originalFetch.apply(this, arguments);
    if (response.status === 401 || response.status === 403) {
        window.location.href = '/login';
        return new Promise(() => { }); // Stop execution
    }
    return response;
};

// ─── Logout ──────────────────────────────────────────────────
function logoutCMS() {
    fetch('/api/logout', { method: 'POST' })
        .then(() => { window.location.href = '/login'; })
        .catch(() => { window.location.href = '/login'; });
}

// ─── Global State ───────────────────────────────────────────
const CMS = {
    socket: null,
    state: {
        alertLevel: 'Observe',
        weaponDetected: false,
        violenceDetected: false,
        faceResults: [],
        ipeto: 0,
        fps: 0,
        frameCount: 0,
        weaponConf: 0,
        violenceConf: 0,
        connected: false,
    },
    alertHistory: [],
    suspects: [],
    streamActive: false,   // camera starts OFF
};

// ─── Router ─────────────────────────────────────────────────
const ROUTES = {
    '#dashboard': { title: 'Live Dashboard', sub: 'Real-time surveillance feed & alerts', page: 'page-dashboard' },
    '#alerts': { title: 'Alert History', sub: 'All triggered events & logs', page: 'page-alerts' },
    '#suspects': { title: 'Suspect Management', sub: 'Manage known persons & identities', page: 'page-suspects' },
    '#training': { title: 'Model Training', sub: 'Trigger and monitor AI model training', page: 'page-training' },
    '#status': { title: 'System Status', sub: 'Engine health & model diagnostics', page: 'page-status' },
    '#settings': { title: 'Settings', sub: 'Configure system parameters', page: 'page-settings' },
};
const DEFAULT_ROUTE = '#dashboard';

function navigate(hash) {
    if (!hash || !ROUTES[hash]) hash = DEFAULT_ROUTE;
    window.location.hash = hash;
}

function handleRoute() {
    const hash = window.location.hash || DEFAULT_ROUTE;
    const route = ROUTES[hash] || ROUTES[DEFAULT_ROUTE];

    document.querySelectorAll('.nav-item').forEach(el =>
        el.classList.toggle('active', el.dataset.route === hash));

    document.getElementById('topbar-title').textContent = route.title;
    document.getElementById('topbar-sub').textContent = route.sub;

    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    const target = document.getElementById(route.page);
    if (target) target.classList.add('active');

    // Page-specific data loads
    if (hash === '#alerts') loadAlertHistory();
    if (hash === '#suspects') renderSuspectPage();
    if (hash === '#status') renderStatusPage();
    if (hash === '#settings') loadSettings();
    if (hash === '#training') loadDatasetStatus();
}

function loadDatasetStatus() {
    fetch('/api/dataset_status')
        .then(r => r.json())
        .then(data => {
            const w = document.getElementById('dataset-weapons-count');
            const v = document.getElementById('dataset-violence-count');
            const f = document.getElementById('dataset-faces-count');
            if (w) w.textContent = `${data.weapons} files`;
            if (v) v.textContent = `${data.violence} files`;
            if (f) f.textContent = `${data.faces} files`;
        })
        .catch(err => console.error('Failed to load dataset status:', err));
}

// ─── Socket.IO ──────────────────────────────────────────────
function initSocket() {
    CMS.socket = io({ reconnectionDelay: 2000 });

    CMS.socket.on('connect', () => {
        CMS.state.connected = true;
        updateConnectionStatus(true);
    });
    CMS.socket.on('disconnect', () => {
        CMS.state.connected = false;
        updateConnectionStatus(false);
    });

    CMS.socket.on('alert_update', data => {
        CMS.state.alertLevel = data.alert_level || 'Observe';
        CMS.state.weaponDetected = data.weapon_detected || false;
        CMS.state.violenceDetected = data.violence_detected || false;
        CMS.state.faceResults = data.face_results || [];
        CMS.state.ipeto = data.ipeto || 0;
        CMS.state.fps = data.fps || 0;
        CMS.state.frameCount = data.frame_count || 0;
        CMS.state.weaponConf = data.weapon_confidence || 0;
        CMS.state.violenceConf = data.violence_confidence || 0;

        const entry = { ...data, timestamp: data.timestamp || new Date().toISOString() };
        CMS.alertHistory.unshift(entry);
        if (CMS.alertHistory.length > 200) CMS.alertHistory.pop();

        if (data.alert_level && data.alert_level !== 'Observe') {
            const last = CMS.alertHistory[1];
            if (!last || last.alert_level !== data.alert_level)
                showToast(data.alert_level, buildAlertMessage(data));
        }

        updateGlobalUI();
        updateDashboard();
        updateAlertBadge(CMS.state.alertLevel);
        updateSidebarCounters();
    });

    CMS.socket.on('train_complete', data => {
        const ok = data.status === 'done';
        appendTrainLog(ok ? '✅ Training pipeline completed!' : `❌ Error: ${data.message}`, ok ? 'success' : 'error');
        document.getElementById('btn-train')?.removeAttribute('disabled');
        showToast(ok ? 'success' : 'danger', ok ? 'All models trained!' : `Training failed: ${data.message}`);
    });
}

function buildAlertMessage(data) {
    const parts = [];
    if (data.weapon_detected) parts.push('⚠ Weapon');
    if (data.violence_detected) parts.push('⚠ Violence');
    (data.face_results || []).filter(f => f.flag === 1).slice(0, 1).forEach(f => parts.push(`👤 ${f.name}`));
    if (data.ipeto > 0) parts.push(`IPETO:${data.ipeto}`);
    return parts.join(' · ') || 'Alert triggered';
}

// ─── Global UI ──────────────────────────────────────────────
function updateGlobalUI() { updateAlertBadge(CMS.state.alertLevel); }

function updateAlertBadge(level) {
    const badge = document.getElementById('alert-badge-top');
    if (badge) { badge.textContent = level; badge.className = `alert-badge-top ${level}`; }
}

function updateConnectionStatus(online) {
    const dot = document.getElementById('status-dot');
    const txt = document.getElementById('status-text');
    if (dot) dot.className = 'status-dot' + (online ? '' : ' offline');
    if (txt) txt.textContent = online ? 'Engine Online' : (CMS.streamActive ? 'Disconnected' : 'Stream Off');
}

function updateSidebarCounters() {
    const cnt = document.getElementById('sidebar-alert-count');
    if (cnt) cnt.textContent = CMS.alertHistory.length;
}

// ─── Dashboard ──────────────────────────────────────────────
function updateDashboard() {
    const s = CMS.state;

    const alertBar = document.getElementById('feed-alert-bar');
    if (alertBar) {
        alertBar.textContent = `⚡ ${s.alertLevel.toUpperCase()}`;
        alertBar.style.color = { Danger: '#ef4444', Caution: '#f97316', Warning: '#eab308', Observe: '#22c55e' }[s.alertLevel] || '#fff';
    }

    setEl('dash-fps', s.fps.toFixed(1));
    setEl('dash-frames', s.frameCount.toLocaleString());
    setEl('dash-ipeto', s.ipeto);
    setEl('dash-faces', s.faceResults.length);

    setActiveCard('card-wd', s.weaponDetected);
    setActiveCard('card-abd', s.violenceDetected);
    setEl('wd-conf', (s.weaponConf * 100).toFixed(0) + '%');
    setEl('abd-conf', (s.violenceConf * 100).toFixed(0) + '%');

    const fpsBadge = document.getElementById('feed-fps-badge');
    if (fpsBadge) fpsBadge.textContent = s.fps.toFixed(1) + ' FPS';

    const wd = document.getElementById('wd-progress');
    const abd = document.getElementById('abd-progress');
    if (wd) wd.style.width = (s.weaponConf * 100).toFixed(0) + '%';
    if (abd) abd.style.width = (s.violenceConf * 100).toFixed(0) + '%';

    // Recent events
    const feed = document.getElementById('live-events');
    if (feed) {
        const recent = CMS.alertHistory.slice(0, 5);
        feed.innerHTML = recent.length === 0
            ? '<div class="empty-state"><div class="empty-icon">🔍</div><div class="empty-title">Monitoring…</div></div>'
            : recent.map(e => `
                <div class="flex items-center gap-3" style="padding:8px 0;border-bottom:1px solid var(--border)">
                  <span class="badge badge-${badgeClass(e.alert_level)}">${e.alert_level}</span>
                  <span class="text-sm text-secondary truncate" style="flex:1">${buildAlertMessage(e)}</span>
                  <span class="text-xs text-muted font-mono">${fmtTime(e.timestamp)}</span>
                </div>`).join('');
    }

    // Suspects in frame
    const susp = document.getElementById('dash-suspect-list');
    if (susp) {
        const suspects = s.faceResults.filter(f => f.flag === 1);
        susp.innerHTML = suspects.length === 0
            ? '<div class="text-sm text-muted" style="text-align:center;padding:12px">No suspects in frame</div>'
            : suspects.map(f => `
                <div class="flex items-center gap-3" style="padding:8px;background:var(--danger-glow);border-radius:6px;border:1px solid var(--danger-dim);margin-bottom:8px">
                  <span style="font-size:1.4rem">⚠️</span>
                  <div><div class="font-bold text-sm">${f.name}</div><div class="text-xs text-muted">Conf: ${(100 - f.confidence).toFixed(0)}%</div></div>
                </div>`).join('');
    }
}

// ─── Alert History ──────────────────────────────────────────
let _alertPage = 1;
let _alertTotal = 0;

function loadAlertHistory(page = 1) {
    _alertPage = page;
    fetch(`/api/alert_history?n=50&page=${page}`)
        .then(r => r.json())
        .then(data => {
            _alertTotal = data.total || 0;
            const all = data.alerts || [];
            // Merge with in-memory history for page 1
            const merged = page === 1 ? [...all, ...CMS.alertHistory.filter(
                e => !all.find(a => a.timestamp === e.timestamp)
            )] : all;
            renderAlertTable(merged, data.pages || 1);
        })
        .catch(() => renderAlertTable(CMS.alertHistory, 1));
}

function renderAlertTable(entries, totalPages = 1) {
    const tbody = document.getElementById('alert-tbody');
    if (!tbody) return;
    setEl('alert-total', _alertTotal || entries.length);

    if (entries.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7"><div class="empty-state"><div class="empty-icon">📋</div>
            <div class="empty-title">No alerts recorded yet</div>
            <div class="empty-sub">Start the stream to begin logging</div></div></td></tr>`;
    } else {
        tbody.innerHTML = entries.map(e => `
            <tr class="alert-row-${e.alert_level || 'Observe'}">
              <td class="font-mono text-xs">${fmtDateTime(e.timestamp)}</td>
              <td><span class="badge badge-${badgeClass(e.alert_level)}">${e.alert_level || '—'}</span></td>
              <td>${e.weapon_detected ? '<span style="color:var(--danger)">⚠ Yes</span>' : '<span class="text-muted">No</span>'}</td>
              <td>${e.violence_detected ? '<span style="color:var(--caution)">⚠ Yes</span>' : '<span class="text-muted">No</span>'}</td>
              <td>${e.ipeto ?? 0}</td>
              <td class="font-mono">${(e.fps || 0).toFixed(1)}</td>
              <td>${e.frame_count || '—'}</td>
            </tr>`).join('');
    }

    // Pagination controls
    let pag = document.getElementById('alert-pagination');
    if (!pag) {
        pag = document.createElement('div');
        pag.id = 'alert-pagination';
        pag.style.cssText = 'display:flex;gap:8px;align-items:center;justify-content:flex-end;margin-top:12px;font-size:.8rem';
        tbody.closest('.card')?.after(pag);
    }
    pag.innerHTML = totalPages <= 1 ? '' : `
        <button class="btn btn-ghost btn-sm" onclick="loadAlertHistory(${_alertPage - 1})" ${_alertPage <= 1 ? 'disabled' : ''}>← Prev</button>
        <span class="text-muted">Page ${_alertPage} / ${totalPages}</span>
        <button class="btn btn-ghost btn-sm" onclick="loadAlertHistory(${_alertPage + 1})" ${_alertPage >= totalPages ? 'disabled' : ''}>Next →</button>`;
}

// ─── Suspect Management ─────────────────────────────────────
function renderSuspectPage() {
    loadSuspectsFromDB();
    loadSuspectCounters();
}

function loadSuspectsFromDB() {
    const grid = document.getElementById('suspect-grid');
    if (grid) grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1"><div class="empty-title">Loading…</div></div>';

    fetch('/api/suspects')
        .then(r => r.json())
        .then(data => {
            CMS.suspects = data.suspects || [];
            renderSuspectGrid(CMS.suspects);
            loadSuspectDBTable(CMS.suspects);
        })
        .catch(() => { if (grid) grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1"><div class="empty-title">Failed to load</div></div>'; });
}

function renderSuspectGrid(suspects) {
    const grid = document.getElementById('suspect-grid');
    if (!grid) return;

    if (suspects.length === 0) {
        grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1">
            <div class="empty-icon">👤</div>
            <div class="empty-title">No persons in database</div>
            <div class="empty-sub">Add a suspect or law enforcer using the buttons above</div></div>`;
        return;
    }
    grid.innerHTML = suspects.map(s => {
        const isLaw = s.role === 0;
        const emoji = isLaw ? '🛡' : '🚨';
        const roleLabel = isLaw ? 'Law Enforcer' : 'Suspect';
        const badgeCls = isLaw ? 'badge-success' : 'badge-danger';
        const created = s.created_at ? fmtDateTime(s.created_at) : '—';
        return `
        <div class="suspect-card" id="suspect-card-${s.id}">
          <div class="flex items-center gap-3">
            <div class="suspect-avatar ${isLaw ? 'law' : ''}">${emoji}</div>
            <div style="flex:1">
              <div class="suspect-name">${s.name}</div>
              <div class="suspect-id">ID #${s.id} · Added ${created}</div>
            </div>
            <span class="badge ${badgeCls}">${roleLabel}</span>
          </div>
          ${s.notes ? `<div class="text-xs text-muted mt-2">${s.notes}</div>` : ''}
          <div class="flex gap-2 mt-3">
            <button class="btn btn-ghost btn-sm" style="flex:1;font-size:.7rem"
              onclick="deleteSuspect(${s.id}, '${s.name.replace(/'/g, "\\'")}')">
              🗑 Remove
            </button>
          </div>
        </div>`;
    }).join('');
}

function loadSuspectCounters() {
    fetch('/api/suspects')
        .then(r => r.json())
        .then(data => {
            const suspects = data.suspects || [];
            setEl('suspect-count', suspects.filter(s => s.role === 1).length);
            setEl('law-count', suspects.filter(s => s.role === 0).length);
            setEl('unknown-count', (CMS.state.faceResults || []).filter(f => f.flag === -1 || f.name === 'Unknown').length);
        }).catch(() => { });
}

function loadSuspectDBTable(suspects) {
    const tbody = document.getElementById('db-tbody');
    if (!tbody) return;
    if (suspects.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4"><div class="empty-state"><div class="empty-title">No records — add suspects above</div></div></td></tr>';
        return;
    }
    tbody.innerHTML = suspects.map(s => `
        <tr>
          <td class="font-mono text-xs">#${s.id}</td>
          <td class="font-bold">${s.name}</td>
          <td>${s.role === 0 ? '<span class="badge badge-success">Law Enforcer</span>' : '<span class="badge badge-danger">Suspect</span>'}</td>
          <td><span class="badge badge-success">Active</span></td>
        </tr>`).join('');
}

function deleteSuspect(id, name) {
    if (!confirm(`Remove "${name}" from the database?`)) return;
    fetch(`/api/suspects/${id}`, { method: 'DELETE' })
        .then(r => r.json())
        .then(data => {
            showToast('success', data.message || `${name} removed`);
            document.getElementById(`suspect-card-${id}`)?.remove();
            loadSuspectCounters();
        })
        .catch(() => showToast('danger', 'Delete failed'));
}

// ─── Status Page ─────────────────────────────────────────────
function renderStatusPage() {
    fetch('/api/system/status')
        .then(r => r.json())
        .then(data => {
            // Live metrics from last known state
            setEl('status-fps-val', CMS.state.fps.toFixed(1));
            setEl('status-frames-val', CMS.state.frameCount.toLocaleString());
            setEl('status-faces-val', CMS.state.faceResults.length);
            setEl('status-ipeto-val', CMS.state.ipeto);

            const alertEl = document.getElementById('status-alert-val');
            if (alertEl) {
                alertEl.textContent = CMS.state.alertLevel;
                alertEl.className = `badge badge-${badgeClass(CMS.state.alertLevel)}`;
            }

            // Model file status (real)
            const models = data.models || {};
            const modelMap = {
                'model-weapon': 'weapon_detector.pt',
                'model-violence': 'violence_model.h5',
                'model-face': 'recognizer.yml',
            };
            Object.entries(modelMap).forEach(([elId, key]) => {
                const el = document.getElementById(elId);
                const ok = models[key];
                if (el) el.innerHTML = ok
                    ? '<span class="badge badge-success">✓ Ready</span>'
                    : '<span class="badge badge-danger">✗ Not trained</span>';
            });

            // DB stats
            const dbStats = data.db || {};
            setEl('status-db-alerts', dbStats.total_alerts ?? '—');
            setEl('status-db-suspects', dbStats.total_suspects ?? '—');
            setEl('status-uptime', data.uptime || '—');
            setEl('status-stream', data.stream_active ? '🟢 Active' : '🔴 Stopped');
        })
        .catch(() => { });
}

// ─── Settings ────────────────────────────────────────────────
function loadSettings() {
    fetch('/api/settings')
        .then(r => r.json())
        .then(data => {
            // Sliders
            const setSlider = (id, valId, val) => {
                const el = document.getElementById(id);
                if (el) { el.value = val; }
                const vEl = document.getElementById(valId);
                if (vEl) vEl.textContent = id.includes('face') ? val : Math.round(val * 100) + '%';
            };
            setSlider('thresh-weapon', 'thresh-weapon-val', data.thresh_weapon || 0.5);
            setSlider('thresh-violence', 'thresh-violence-val', data.thresh_violence || 0.5);
            setSlider('thresh-face', 'thresh-face-val', data.thresh_face || 80);

            const maxEl = document.getElementById('setting-maxalerts');
            const wsEl = document.getElementById('setting-ws-interval');
            if (maxEl) maxEl.value = data.max_alerts || 200;
            if (wsEl) wsEl.value = data.ws_interval || 1;

            const srcEl = document.getElementById('setting-source');
            if (srcEl && data.camera_source !== undefined) {
                srcEl.value = data.camera_source;
            }
        })
        .catch(() => { });
}

function saveSettings() {
    const get = id => document.getElementById(id)?.value;
    const payload = {
        thresh_weapon: get('thresh-weapon') || '0.5',
        thresh_violence: get('thresh-violence') || '0.5',
        thresh_face: get('thresh-face') || '80',
        max_alerts: get('setting-maxalerts') || '200',
        ws_interval: get('setting-ws-interval') || '1',
        camera_source: get('setting-source') || '0',
    };
    fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    })
        .then(r => r.json())
        .then(data => showToast('success', data.message || 'Settings saved'))
        .catch(() => showToast('danger', 'Failed to save settings'));
}

// ─── Training ────────────────────────────────────────────────
function startTraining() {
    const btn = document.getElementById('btn-train');
    if (btn) btn.setAttribute('disabled', 'true');
    appendTrainLog('⏳ Training request sent…', 'info');

    fetch('/train', { method: 'POST' })
        .then(r => r.json())
        .then(data => {
            appendTrainLog('✅ ' + (data.message || 'Training started in background'), 'success');
            appendTrainLog('Pipeline: Alg1 → Alg2 (YOLO) → Alg3 (MobileNet) → Alg4 (LBPH)', 'info');
            appendTrainLog('This may take several minutes. Watch for completion toast.', 'warn');
        })
        .catch(e => {
            appendTrainLog('❌ ' + e.message, 'error');
            btn?.removeAttribute('disabled');
        });
}

function appendTrainLog(msg, type = 'info') {
    const log = document.getElementById('train-log');
    if (!log) return;
    const line = document.createElement('div');
    line.className = `log-${type}`;
    line.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
    log.appendChild(line);
    log.scrollTop = log.scrollHeight;
}

// ─── Suspect Modals ──────────────────────────────────────────
function openAddSuspectModal() { document.getElementById('modal-add-suspect')?.classList.add('open'); }
function closeModal(id) { document.getElementById(id)?.classList.remove('open'); }

function submitAddSuspect() {
    const name = document.getElementById('input-suspect-name')?.value.trim();
    const role = document.getElementById('input-suspect-role')?.value;
    if (!name) { showToast('danger', 'Please enter a name'); return; }

    fetch('/api/suspects', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, role: parseInt(role) }),
    })
        .then(r => r.json())
        .then(data => {
            showToast('success', data.message || 'Added');
            closeModal('modal-add-suspect');
            document.getElementById('input-suspect-name').value = '';
            loadSuspectsFromDB();   // refresh grid
        })
        .catch(() => showToast('danger', 'Failed to add'));
}

// ─── Stream Toggle ───────────────────────────────────────────
function _applyStreamState(isActive) {
    CMS.streamActive = isActive;
    const btn = document.getElementById('btn-stream-toggle');
    const img = document.getElementById('live-feed-img');
    const badge = document.querySelector('.feed-badge');

    if (isActive) {
        if (btn) { btn.textContent = '⏹ Stop Stream'; btn.className = 'btn btn-danger btn-sm'; }
        if (img) img.src = '/video_feed?' + Date.now();
        if (badge) badge.style.opacity = '1';
    } else {
        if (btn) { btn.textContent = '▶ Start Stream'; btn.className = 'btn btn-primary btn-sm'; }
        if (img) img.src = '';
        if (badge) badge.style.opacity = '0.3';
        setEl('dash-fps', '0.0'); setEl('dash-frames', '0');
        updateConnectionStatus(false);
    }
}

function toggleStream() {
    const btn = document.getElementById('btn-stream-toggle');
    if (btn) btn.setAttribute('disabled', 'true');

    fetch('/api/toggle_stream', { method: 'POST' })
        .then(r => r.json())
        .then(data => {
            _applyStreamState(data.streaming);
            showToast(data.streaming ? 'success' : 'caution', data.message);
        })
        .catch(e => showToast('danger', 'Stream toggle failed: ' + e.message))
        .finally(() => { document.getElementById('btn-stream-toggle')?.removeAttribute('disabled'); });
}

// ─── Toast ───────────────────────────────────────────────────
function showToast(type, message, duration = 5000) {
    const container = document.getElementById('toast-container');
    if (!container) return;
    const icons = { danger: '🚨', caution: '⚠️', warning: '⚡', success: '✅', info: 'ℹ️' };
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `<span class="toast-icon">${icons[type] || '📢'}</span><span>${message}</span>`;
    container.appendChild(toast);
    setTimeout(() => { toast.classList.add('removing'); setTimeout(() => toast.remove(), 350); }, duration);
}

// ─── Utilities ───────────────────────────────────────────────
const alertColors = { Danger: '#ef4444', Caution: '#f97316', Warning: '#eab308', Observe: '#22c55e' };
function badgeClass(l) { return { Danger: 'danger', Caution: 'caution', Warning: 'warning', Observe: 'success' }[l] || 'muted'; }

function setEl(id, val) { const el = document.getElementById(id); if (el) el.textContent = val; }

function setActiveCard(id, active) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.toggle('danger', active);
    const ind = el.querySelector('.detect-indicator');
    if (ind) { ind.textContent = active ? '⚠ DETECTED' : '✓ Clear'; ind.style.color = active ? 'var(--danger)' : 'var(--observe)'; }
}

function fmtTime(iso) { return iso ? new Date(iso).toLocaleTimeString('en-GB') : '—'; }
function fmtDateTime(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    return d.toLocaleDateString('en-GB') + ' ' + d.toLocaleTimeString('en-GB');
}

function toggleSidebar() { document.querySelector('.sidebar')?.classList.toggle('open'); }

function filterAlerts(level) {
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.toggle('active', b.dataset.filter === level));
    document.querySelectorAll('#alert-tbody tr').forEach(row => {
        row.style.display = (level === 'All' || row.className.includes(level)) ? '' : 'none';
    });
}

function startClock() {
    const tick = () => { const el = document.getElementById('topbar-clock'); if (el) el.textContent = new Date().toLocaleTimeString('en-GB'); };
    tick(); setInterval(tick, 1000);
}

// ─── Boot ────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    window.addEventListener('hashchange', handleRoute);
    handleRoute();
    initSocket();
    startClock();

    document.querySelectorAll('.nav-item').forEach(el => {
        el.addEventListener('click', () => {
            navigate(el.dataset.route);
            document.querySelector('.sidebar')?.classList.remove('open');
        });
    });

    // Camera starts OFF
    _applyStreamState(false);

    // Sync stream state from server on page load
    fetch('/api/alerts')
        .then(r => r.json())
        .then(data => {
            updateAlertBadge(data.alert_level || 'Observe');
            // If server says stream is active (e.g. page reload), sync button
            if (data.stream_active) _applyStreamState(true);
        })
        .catch(() => { });
});
