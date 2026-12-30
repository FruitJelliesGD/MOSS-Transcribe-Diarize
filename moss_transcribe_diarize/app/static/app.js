import {
  getLocale,
  initI18n,
  localizedError,
  setLocale,
  t,
  tp,
} from './i18n.js';

const RUNNING_STATES = new Set(['queued', 'loading_model', 'preparing_audio', 'transcribing', 'reidentifying', 'merging', 'postprocessing', 'rendering']);
const ETA_PENDING_STATES = new Set(['loading_model', 'preparing_audio', 'transcribing', 'reidentifying']);
const ETA_ESTIMATE_STATES = new Set(['transcribing', 'reidentifying', 'merging', 'postprocessing']);
const ETA_MIN_TRANSCRIBING_PROGRESS = 0.10;
const EDIT_STATES = new Set(['waiting_review', 'rendering', 'done']);
const TERMINAL_STATES = new Set(['waiting_review', 'done', 'failed', 'cancelled']);
const TASK_STATUS_SUMMARY_GROUPS = [
  { key: 'all', labelKey: 'jobs.summary.total' },
  { key: 'running', labelKey: 'jobs.filter.running' },
  { key: 'waiting_review', labelKey: 'status.waiting_review' },
  { key: 'done', labelKey: 'status.done' },
  { key: 'failed', labelKey: 'status.failed' },
  { key: 'cancelled', labelKey: 'status.cancelled' },
];
const REQUEST_TIMEOUT_MS = 30 * 60 * 1000;
const AUDIO_ONLY_EXTENSIONS = new Set([
  'aac', 'aif', 'aiff', 'amr', 'flac', 'm4a', 'mp3', 'oga', 'ogg', 'opus', 'wav', 'wma'
]);
const fileInput = document.querySelector('#file');
const dropZoneEl = document.querySelector('#dropZone');
const selectedFileInfoEl = document.querySelector('#selectedFileInfo');
const importTitleEl = document.querySelector('#importTitle');
const rerunSourceEl = document.querySelector('#rerunSource');
const promptInput = document.querySelector('#prompt');
const advancedDetails = document.querySelector('.advanced');
const maxNewTokensInput = document.querySelector('#maxNewTokens');
const maxLenInput = document.querySelector('#maxLen');
const windowSecondsInput = document.querySelector('#windowSeconds');
const overlapSecondsInput = document.querySelector('#overlapSeconds');
const speakerReidInput = document.querySelector('#speakerReid');
const decodingSelect = document.querySelector('#decoding');
const temperatureInput = document.querySelector('#temperature');
const uploadBtn = document.querySelector('#upload');
const newTaskBtn = document.querySelector('#newTask');
const refreshJobsBtn = document.querySelector('#refreshJobs');
const sidebarToggleBtn = document.querySelector('#sidebarToggle');
const deleteCurrentBtn = document.querySelector('#deleteCurrent');
const cancelCurrentBtn = document.querySelector('#cancelJob');
const rerunFromProcessingBtn = document.querySelector('#rerunFromProcessing');
const openNewBtn = document.querySelector('#openNew');
const saveBtn = document.querySelector('#save');
const renderBtn = document.querySelector('#render');
const cancelRenderBtn = document.querySelector('#cancelRender');
const rerunBtn = document.querySelector('#rerun');
const saveStatusEl = document.querySelector('#saveStatus');
const importView = document.querySelector('#importView');
const processingView = document.querySelector('#processingView');
const workbench = document.querySelector('#workbench');
const runtimeEl = document.querySelector('#runtime');
const modelSummaryEl = document.querySelector('#modelSummary');
const jobListEl = document.querySelector('#jobList');
const jobCountEl = document.querySelector('#jobCount');
const taskStatusSummaryEl = document.querySelector('#taskStatusSummary');
const taskControlsEl = document.querySelector('.task-controls');
const jobSearchInput = document.querySelector('#jobSearch');
const jobStatusFilter = document.querySelector('#jobStatusFilter');
const jobSortSelect = document.querySelector('#jobSort');
const importErrorEl = document.querySelector('#importError');
const processTitleEl = document.querySelector('#processTitle');
const processNameEl = document.querySelector('#processName');
const processMetaEl = document.querySelector('#processMeta');
const processProgressEl = document.querySelector('#processProgress');
const processBarEl = document.querySelector('#processBar');
const processEtaEl = document.querySelector('#processEta');
const processErrorEl = document.querySelector('#processError');
const cancelUploadBtn = document.querySelector('#cancelUpload');
const selectedNameEl = document.querySelector('#selectedName');
const taskStatusEl = document.querySelector('#taskStatus');
const taskUsageEl = document.querySelector('#taskUsage');
const taskParamsEl = document.querySelector('#taskParams');
const taskNoticeEl = document.querySelector('#taskNotice');
const modelInfoEl = document.querySelector('#modelinfo');
const audioOnlyNoticeEl = document.querySelector('#audioOnlyNotice');
const tbody = document.querySelector('#segments');
const speakerMapEl = document.querySelector('#speakerMap');
const undoSubtitleBtn = document.querySelector('#undoSubtitle');
const redoSubtitleBtn = document.querySelector('#redoSubtitle');
const addSegmentBtn = document.querySelector('#addSegment');
const deleteSegmentBtn = document.querySelector('#deleteSegment');
const splitSegmentBtn = document.querySelector('#splitSegment');
const mergeSegmentBtn = document.querySelector('#mergeSegment');
const startAtPlaybackBtn = document.querySelector('#startAtPlayback');
const endAtPlaybackBtn = document.querySelector('#endAtPlayback');
const followPlaybackToggle = document.querySelector('#followPlayback');
const subtitleFindInput = document.querySelector('#subtitleFind');
const subtitleReplaceInput = document.querySelector('#subtitleReplace');
const findPreviousBtn = document.querySelector('#findPrevious');
const findNextBtn = document.querySelector('#findNext');
const replaceOneBtn = document.querySelector('#replaceOne');
const replaceAllBtn = document.querySelector('#replaceAll');
const editorStatusEl = document.querySelector('#editorStatus');
const editorValidationEl = document.querySelector('#editorValidation');
const editorFindRowEl = document.querySelector('.editor-find-row');
const toggleFindRowBtn = document.querySelector('#toggleFindRow');
const batchSpeakerTarget = document.querySelector('#batchSpeakerTarget');
const batchSpeakerReplacement = document.querySelector('#batchSpeakerReplacement');
const batchSpeakerApplyBtn = document.querySelector('#batchSpeakerApply');
const videoStage = document.querySelector('#videoStage');
const videoShell = document.querySelector('.video-shell');
const preview = document.querySelector('#preview');
const subtitleOverlay = document.querySelector('#subtitleOverlay');
const previewToolbarEl = document.querySelector('#previewToolbar');
const previewModeToggleEl = document.querySelector('#previewModeToggle');
const previewErrorEl = document.querySelector('#previewError');
const previewFrameEl = document.querySelector('.preview-frame');
const togglePlaybackBtn = document.querySelector('#togglePlayback');
const toggleMuteBtn = document.querySelector('#toggleMute');
const volumeRangeEl = document.querySelector('#volumeRange');
const previewTimeEl = document.querySelector('#previewTime');
const playbackRateSelect = document.querySelector('#playbackRate');
const toggleFullscreenBtn = document.querySelector('#toggleFullscreen');
const waveformWrapEl = document.querySelector('#waveformWrap');
const waveformCanvasEl = document.querySelector('#waveformCanvas');
const waveformStatusEl = document.querySelector('#waveformStatus');
const waveformTooltipEl = document.querySelector('#waveformTooltip');
const waveformZoomEl = document.querySelector('#waveformZoom');
const downloads = document.querySelector('#downloads');
const localeSelect = document.querySelector('#localeSelect');
let jobs = [];
let currentJob = null;
let rerunDraftJob = null;
let runtimeInference = {};
let pollTimer = null;
let refreshJobsSequence = 0;
let ffmpegAvailable = false;
let activeSegmentIndex = -1;
let activeSegmentIndexesKey = null;
let selectedSegmentIndex = -1;
let selectedSegmentIndexes = new Set();
let selectionAnchorIndex = -1;
let suppressSegmentRowClick = false;
let segmentBoxSelection = null;
let assPlayRes = { x: 1920, y: 1080 };
let layoutFitFrame = 0;
let editorDirty = false;
let saveStatusTimer = 0;
let speakerNameMap = {};
let previewSyncRequest = null;
let previewSyncRequestKind = null;
let previewViewingOutput = false;
let previewErrorKey = '';
let autoCollapsedSidebar = false;
let compactSidebarUserOverride = false;
let runtimeState = 'checking';
let runtimeModelInfo = {};
let currentSaveState = 'saved';
let currentSaveMessageKey = 'save.saved';
let currentSaveMessageParams = {};
let importErrorDescriptor = null;
let taskNoticeDescriptor = null;
let activeSubmission = null;
const assFontLineHeightFactor = 1.448;
const speakerPalette = ['#ffffff', '#ffe75b', '#8ff286', '#ffa7bb', '#ffd700', '#6bb5ff', '#db8eff', '#d8d8d8'];
const EDITOR_HISTORY_LIMIT = 60;
let editorHistory = [];
let editorHistoryIndex = -1;
let savedEditorKey = '';
let searchCursor = null;
let editorStatusDescriptor = null;
let editingTableRenderInProgress = false;
const jobTimeFormatterCache = new Map();
const waveformCache = new Map();
let waveformData = null;
let waveformJobId = null;
let waveformRequestSequence = 0;
let waveformBaseCanvas = null;
let waveformBaseDirty = true;
let waveformHoverRatio = null;
let waveformStatusKey = '';
let waveformZoom = 1;
let waveformViewStart = 0;
let waveformFollowRaf = 0;
let waveformFollowLastTime = 0;
let waveformSegments = [];
let waveformDragState = null;
let waveformDragSelection = null;
let suppressWaveformClick = false;
let activeSegmentIndexes = new Set();
let lastPlaybackClockText = '';
let previewFullscreen = false;

class SubmissionError extends Error {
  constructor(fallbackKey, data = null) {
    super(fallbackKey);
    this.name = 'SubmissionError';
    this.fallbackKey = fallbackKey;
    this.data = data;
  }
}

function apiUrl(path) {
  const clean = String(path).replace(/^\/+/, '');
  const basePath = window.location.pathname.endsWith('/') ? window.location.pathname : window.location.pathname + '/';
  return new URL(clean, window.location.origin + basePath).toString();
}

async function refreshRuntime() {
  try {
    const res = await fetch(apiUrl('api/runtime'), { cache: 'no-store' });
    if (!res.ok) throw new Error('runtime status ' + res.status);
    const data = await res.json();
    ffmpegAvailable = !!(data.ffmpeg && data.ffmpeg.available);
    runtimeState = ffmpegAvailable ? 'available' : 'unavailable';
    runtimeModelInfo = data.model || {};
    renderRuntimeStatus();
    if (importErrorDescriptor && importErrorDescriptor.fallbackKey === 'runtime.connectionHelp') clearImportError();
    updateBurnAction(currentJob);
    applyInferenceDefaults(data.inference || {});
    renderModelInfo(runtimeModelInfo);
  } catch (err) {
    ffmpegAvailable = false;
    runtimeState = 'apiUnavailable';
    runtimeModelInfo = {};
    renderRuntimeStatus();
    updateBurnAction(currentJob);
    renderModelInfo({});
    setImportError(null, 'runtime.connectionHelp');
  }
}

function renderRuntimeStatus() {
  const key = `runtime.${runtimeState}`;
  runtimeEl.textContent = t(key);
  runtimeEl.className = 'pill ' + (runtimeState === 'available' ? 'ok' : runtimeState === 'checking' ? '' : 'bad');
}

function setImportError(data, fallbackKey, kind = 'error') {
  importErrorDescriptor = { data, fallbackKey, kind };
  renderImportError();
}

function clearImportError() {
  importErrorDescriptor = null;
  importErrorEl.textContent = '';
  importErrorEl.className = 'error';
}

function renderImportError() {
  if (!importErrorDescriptor) return;
  const { data, fallbackKey, kind } = importErrorDescriptor;
  importErrorEl.textContent = localizedError(data, fallbackKey);
  importErrorEl.className = 'error' + (kind === 'notice' ? ' notice' : '');
}

function applyInferenceDefaults(defaults) {
  runtimeInference = { ...defaults };
  if (!promptInput.value && defaults.prompt) promptInput.value = defaults.prompt;
  if (defaults.max_new_tokens) maxNewTokensInput.value = defaults.max_new_tokens;
  if (defaults.max_length) maxLenInput.value = defaults.max_length;
  if (defaults.window_seconds) windowSecondsInput.value = defaults.window_seconds;
  if (defaults.overlap_seconds != null) overlapSecondsInput.value = defaults.overlap_seconds;
  if (defaults.speaker_reid != null) speakerReidInput.checked = Boolean(defaults.speaker_reid);
  if (defaults.decoding) decodingSelect.value = defaults.decoding;
  if (defaults.temperature) temperatureInput.value = defaults.temperature;
  updateDecodingControls();
}

function compactModelPath(path) {
  const parts = String(path || '').replace(/\\/g, '/').split('/').filter(Boolean);
  return parts.slice(-2).join('/') || String(path || '');
}

function renderModelInfo(model) {
  const detailParts = [];
  const summaryParts = [];
  if (model.backend) {
    detailParts.push(t('model.backend', { value: model.backend }));
    summaryParts.push(model.backend);
  }
  if (model.device) {
    detailParts.push(t('model.device', { value: model.device }));
    summaryParts.push(model.device);
  }
  if (model.dtype) {
    detailParts.push(t('model.dtype', { value: model.dtype }));
    summaryParts.push(model.dtype);
  }
  if (model.path) {
    detailParts.push(t('model.path', { value: compactModelPath(model.path) }));
    summaryParts.push(compactModelPath(model.path));
  }
  const processor = model.processor || {};
  if (processor.time_marker_every_seconds) {
    detailParts.push(t('model.timeMarker', { value: processor.time_marker_every_seconds }));
  }
  const summary = summaryParts.join(' · ') || t('model.unavailable');
  const details = detailParts.join(' · ') || summary;
  modelSummaryEl.textContent = summary;
  modelSummaryEl.title = model.path ? details + ' · ' + model.path : details;
  modelInfoEl.textContent = details;
}

function isAudioOnlyJob(job) {
  if (!job) return false;
  const name = String(job.media_name || job.input_path || '').split(/[?#]/, 1)[0];
  const match = name.match(/\.([A-Za-z0-9]+)$/);
  return !!match && AUDIO_ONLY_EXTENSIONS.has(match[1].toLowerCase());
}

function jobMediaKind(job) {
  const name = String((job && (job.media_name || job.input_path)) || '').split(/[?#]/, 1)[0];
  const match = name.match(/\.([A-Za-z0-9]+)$/);
  if (!match) return '';
  return AUDIO_ONLY_EXTENSIONS.has(match[1].toLowerCase()) ? 'audio' : 'video';
}

function updateBurnAction(job = currentJob) {
  const rendering = !!job && job.status === 'rendering';
  const audioOnly = isAudioOnlyJob(job);
  workbench.classList.toggle('audio-only-job', audioOnly);
  renderBtn.classList.toggle('is-hidden', audioOnly);
  toggleFullscreenBtn.classList.toggle('is-hidden', audioOnly);
  renderBtn.disabled = !job || !ffmpegAvailable || rendering || audioOnly;
  if (!ffmpegAvailable) renderBtn.textContent = t('actions.ffmpegUnavailable');
  else if (rendering) renderBtn.textContent = t('actions.burning');
  else renderBtn.textContent = t('actions.burnVideo');
  audioOnlyNoticeEl.textContent = audioOnly ? t('notice.audioOnly') : '';
  audioOnlyNoticeEl.classList.toggle('is-hidden', !audioOnly);
}

function updateDecodingControls() {
  temperatureInput.disabled = decodingSelect.value !== 'sample';
}

function scheduleLayoutFit() {
  if (layoutFitFrame) cancelAnimationFrame(layoutFitFrame);
  layoutFitFrame = requestAnimationFrame(() => {
    layoutFitFrame = 0;
    fitVideoStageToMedia();
  });
}

function setSidebarCollapsed(collapsed, persist = true) {
  document.body.classList.toggle('sidebar-collapsed', collapsed);
  const label = t(collapsed ? 'sidebar.expand' : 'sidebar.collapse');
  sidebarToggleBtn.setAttribute('aria-label', label);
  sidebarToggleBtn.title = label;
  if (persist) {
    try {
      localStorage.setItem('mtdSidebarCollapsed', collapsed ? '1' : '0');
    } catch (err) {}
  }
  scheduleLayoutFit();
}

function restoreSidebarState() {
  try {
    setSidebarCollapsed(localStorage.getItem('mtdSidebarCollapsed') === '1', false);
  } catch (err) {
    setSidebarCollapsed(false);
  }
}

function applyViewportSidebarPolicy() {
  const width = window.innerWidth;
  const compact = width > 900 && width <= 1150;
  if (compact) {
    if (!compactSidebarUserOverride && !document.body.classList.contains('sidebar-collapsed')) {
      autoCollapsedSidebar = true;
      setSidebarCollapsed(true, false);
    }
    return;
  }
  compactSidebarUserOverride = false;
  if (autoCollapsedSidebar) {
    autoCollapsedSidebar = false;
    let stored = false;
    try {
      stored = localStorage.getItem('mtdSidebarCollapsed') === '1';
    } catch (err) {}
    setSidebarCollapsed(stored, false);
  }
}

function setSaveState(state, messageKey, messageParams = {}) {
  if (saveStatusTimer) {
    clearTimeout(saveStatusTimer);
    saveStatusTimer = 0;
  }
  currentSaveState = state;
  currentSaveMessageKey = messageKey;
  currentSaveMessageParams = messageParams;
  saveStatusEl.className = 'save-status ' + state;
  saveStatusEl.textContent = t(messageKey, messageParams);
  const showButton = state === 'dirty' || state === 'saving' || state === 'error';
  saveBtn.classList.toggle('is-hidden', !showButton);
  saveBtn.classList.toggle('primary', showButton);
  saveBtn.classList.toggle('saved', false);
  saveBtn.disabled = state === 'saving' || !currentJob;
  if (state === 'saving') saveBtn.textContent = t('actions.saving');
  else if (state === 'error') saveBtn.textContent = t('actions.retrySave');
  else saveBtn.textContent = t('actions.saveChanges');
}

function setEditorDirty(dirty) {
  editorDirty = dirty;
  if (dirty) setSaveState('dirty', 'save.dirty');
  else setSaveState('saved', 'save.saved');
}

function cloneSpeakerNames(names = speakerNameMap) {
  return Object.fromEntries(
    Object.entries(names || {})
      .map(([speaker, name]) => [String(speaker), String(name || '').trim()])
      .filter(([speaker, name]) => speaker && name)
  );
}

function parseSegmentTimeInput(input) {
  const raw = input ? String(input.value).trim() : '';
  return raw ? Number(raw) : Number.NaN;
}

function captureEditorSnapshot() {
  const inputNames = collectSpeakerNames();
  return {
    segments: collectSegments(),
    speakerNames: cloneSpeakerNames({ ...speakerNameMap, ...inputNames }),
  };
}

function editorSnapshotKey(snapshot) {
  const speakerNames = cloneSpeakerNames(snapshot.speakerNames);
  return JSON.stringify({
    segments: snapshot.segments.map((segment) => ({
      id: String(segment.id || ''),
      start: Number.isFinite(Number(segment.start)) ? Number(segment.start) : null,
      end: Number.isFinite(Number(segment.end)) ? Number(segment.end) : null,
      speaker: String(segment.speaker || ''),
      text: String(segment.text || ''),
    })),
    speakerNames: Object.keys(speakerNames).sort().map((speaker) => [speaker, speakerNames[speaker]]),
  });
}

function currentEditorDomKey() {
  return JSON.stringify({
    content: editorSnapshotKey(captureEditorSnapshot()),
    style: collectSubtitleStyle(),
  });
}

function updateEditorHistoryControls() {
  undoSubtitleBtn.disabled = !currentJob || editorHistoryIndex <= 0;
  redoSubtitleBtn.disabled = !currentJob || editorHistoryIndex < 0 || editorHistoryIndex >= editorHistory.length - 1;
  updateSegmentActionControls();
}

function updateSegmentActionControls() {
  const rows = tbody.querySelectorAll('tr');
  const targetIndex = currentSelectedSegmentIndex();
  const hasTarget = targetIndex >= 0 && targetIndex < rows.length;
  deleteSegmentBtn.disabled = !currentJob || !hasTarget;
  splitSegmentBtn.disabled = !currentJob || !hasTarget;
  startAtPlaybackBtn.disabled = !currentJob || !hasTarget;
  endAtPlaybackBtn.disabled = !currentJob || !hasTarget;
  mergeSegmentBtn.disabled = !currentJob || !hasTarget || targetIndex + 1 >= rows.length;
  addSegmentBtn.disabled = !currentJob;
  const hasSpeaker = currentJob && batchSpeakerTarget.options.length > 0;
  batchSpeakerTarget.disabled = !hasSpeaker;
  batchSpeakerReplacement.disabled = !hasSpeaker;
  batchSpeakerApplyBtn.disabled = !hasSpeaker;
}

function recordEditorHistory(snapshot = captureEditorSnapshot()) {
  const key = editorSnapshotKey(snapshot);
  const current = editorHistory[editorHistoryIndex];
  if (current && editorSnapshotKey(current) === key) {
    updateEditorHistoryControls();
    return false;
  }
  if (editorHistoryIndex < editorHistory.length - 1) {
    editorHistory = editorHistory.slice(0, editorHistoryIndex + 1);
  }
  editorHistory.push({
    segments: snapshot.segments.map((segment) => ({ ...segment })),
    speakerNames: cloneSpeakerNames(snapshot.speakerNames),
  });
  if (editorHistory.length > EDITOR_HISTORY_LIMIT) {
    editorHistory = editorHistory.slice(-EDITOR_HISTORY_LIMIT);
  }
  editorHistoryIndex = editorHistory.length - 1;
  updateEditorHistoryControls();
  return true;
}

function commitPendingEditorHistory() {
  if (editingTableRenderInProgress) return false;
  return recordEditorHistory(captureEditorSnapshot());
}

function resetEditorHistory() {
  const snapshot = captureEditorSnapshot();
  editorHistory = [snapshot];
  editorHistoryIndex = 0;
  savedEditorKey = currentEditorDomKey();
  updateEditorHistoryControls();
}

function clearEditorHistory() {
  editorHistory = [];
  editorHistoryIndex = -1;
  savedEditorKey = '';
  searchCursor = null;
  editorStatusDescriptor = null;
  renderEditorStatus();
  updateEditorHistoryControls();
}

function syncEditorDirtyFromDOM() {
  if (!currentJob) return;
  setEditorDirty(currentEditorDomKey() !== savedEditorKey);
}

function confirmDiscardUnsavedChanges() {
  if (!editorDirty) return true;
  return window.confirm(t('confirm.discardUnsavedChanges'));
}

function selectedJobIdFromUrl() {
  return new URL(window.location.href).searchParams.get('job') || null;
}

function replaceSelectedJobUrl(jobId) {
  const url = new URL(window.location.href);
  if (jobId) url.searchParams.set('job', String(jobId));
  else url.searchParams.delete('job');
  if (url.href !== window.location.href) {
    window.history.replaceState(window.history.state, '', url);
  }
}

window.addEventListener('beforeunload', (event) => {
  if (!editorDirty) return;
  event.preventDefault();
  event.returnValue = '';
});

window.addEventListener('popstate', () => {
  void restoreSelectionFromUrl();
});

decodingSelect.addEventListener('change', updateDecodingControls);
localeSelect.addEventListener('change', async () => {
  localeSelect.disabled = true;
  try {
    await setLocale(localeSelect.value);
    refreshLocalizedUI();
  } finally {
    localeSelect.disabled = false;
  }
});

newTaskBtn.addEventListener('click', openImportViewFromUser);
openNewBtn.addEventListener('click', openImportViewFromUser);
refreshJobsBtn.addEventListener('click', () => refreshJobs());
sidebarToggleBtn.addEventListener('click', () => {
  if (window.innerWidth > 900 && window.innerWidth <= 1150) {
    compactSidebarUserOverride = true;
    autoCollapsedSidebar = false;
  }
  setSidebarCollapsed(!document.body.classList.contains('sidebar-collapsed'));
});
deleteCurrentBtn.addEventListener('click', async () => {
  if (currentJob) await deleteJob(currentJob.id);
});
cancelCurrentBtn.addEventListener('click', async () => {
  if (currentJob) await cancelJob(currentJob.id, cancelCurrentBtn);
});
rerunFromProcessingBtn.addEventListener('click', () => {
  if (currentJob) openRerunDraftFromUser(currentJob);
});
cancelRenderBtn.addEventListener('click', async () => {
  if (currentJob) await cancelJob(currentJob.id, cancelRenderBtn);
});

jobSearchInput.addEventListener('input', renderJobList);
jobStatusFilter.addEventListener('change', renderJobList);
jobSortSelect.addEventListener('change', renderJobList);
toggleFindRowBtn.addEventListener('click', () => setEditorFindVisible(editorFindRowEl.hidden));

jobListEl.addEventListener('click', async (event) => {
  const deleteButton = event.target.closest('[data-delete-id]');
  if (deleteButton) {
    event.stopPropagation();
    await deleteJob(deleteButton.dataset.deleteId);
    return;
  }
  const item = event.target.closest('[data-job-id]');
  if (item) await selectJobFromUser(item.dataset.jobId);
});

jobListEl.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' && event.key !== ' ') return;
  if (event.target.closest('button')) return;
  const item = event.target.closest('[data-job-id]');
  if (!item) return;
  event.preventDefault();
  void selectJobFromUser(item.dataset.jobId);
});

fileInput.addEventListener('change', handleFileSelection);
dropZoneEl.addEventListener('dragenter', handleDropDragEnter);
dropZoneEl.addEventListener('dragover', handleDropDragOver);
dropZoneEl.addEventListener('dragleave', handleDropDragLeave);
dropZoneEl.addEventListener('drop', handleFileDrop);
cancelUploadBtn.addEventListener('click', cancelActiveUpload);

uploadBtn.addEventListener('click', () => {
  if (activeSubmission) return;
  if (rerunDraftJob) {
    runSubmission(startRerunDraft, 'rerun');
    return;
  }
  if (!fileInput.files[0]) {
    updateUploadButtonState();
    return;
  }
  runSubmission(startUploadDraft, 'upload');
});

saveBtn.addEventListener('click', async () => {
  await saveSegments();
});

renderBtn.addEventListener('click', async () => {
  if (!currentJob || !ffmpegAvailable || currentJob.status === 'rendering' || isAudioOnlyJob(currentJob)) return;
  const saved = await saveSegments();
  if (!saved) return;
  const style = collectSubtitleStyle();
  const res = await fetch(apiUrl(`api/jobs/${currentJob.id}/render`), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ style })
  });
  const data = await res.json();
  if (!res.ok) setLocalizedTaskNotice(data, 'errors.burnFailed');
  else {
    currentJob = data;
    renderCurrentJob(data);
    await refreshJobs({ keepSelection: true });
  }
});

undoSubtitleBtn.addEventListener('click', undoEditor);
redoSubtitleBtn.addEventListener('click', redoEditor);
addSegmentBtn.addEventListener('click', addSegment);
deleteSegmentBtn.addEventListener('click', deleteSelectedSegment);
splitSegmentBtn.addEventListener('click', splitSelectedSegmentAtPlayback);
mergeSegmentBtn.addEventListener('click', mergeSelectedWithNext);
startAtPlaybackBtn.addEventListener('click', () => {
  setSelectedSegmentTime('start');
  closeToolbarMore();
});
endAtPlaybackBtn.addEventListener('click', () => {
  setSelectedSegmentTime('end');
  closeToolbarMore();
});
document.addEventListener('click', (event) => {
  if (event.target instanceof Element && !event.target.closest('.toolbar-more')) closeToolbarMore();
});
followPlaybackToggle.addEventListener('change', () => {
  ensureWaveformFollow();
  if (!followPlaybackToggle.checked) return;
  syncActiveSegment(undefined, false);
  const tr = tbody.querySelectorAll('tr')[activeSegmentIndex];
  if (tr) scrollSegmentRowIntoView(tr);
});
subtitleFindInput.addEventListener('input', () => {
  searchCursor = null;
  clearSearchMatchHighlight();
  setEditorStatus(null);
});
subtitleFindInput.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter') return;
  event.preventDefault();
  findSubtitleMatch(event.shiftKey ? -1 : 1);
});
findPreviousBtn.addEventListener('click', () => findSubtitleMatch(-1));
findNextBtn.addEventListener('click', () => findSubtitleMatch(1));
replaceOneBtn.addEventListener('click', replaceCurrentSubtitleMatch);
replaceAllBtn.addEventListener('click', replaceAllSubtitleMatches);
batchSpeakerApplyBtn.addEventListener('click', replaceSpeakerEverywhere);

rerunBtn.addEventListener('click', () => {
  if (currentJob) openRerunDraftFromUser(currentJob);
});

preview.addEventListener('timeupdate', syncActiveSegment);
preview.addEventListener('seeked', syncActiveSegment);
preview.addEventListener('play', schedulePreviewSync);
preview.addEventListener('pause', () => {
  stopPreviewSync();
  syncActiveSegment();
});
preview.addEventListener('ended', () => {
  stopPreviewSync();
  syncActiveSegment();
});
preview.addEventListener('loadedmetadata', () => {
  waveformBaseDirty = true;
  fitVideoStageToMedia();
  syncActiveSegment();
  updatePlaybackControls();
});
preview.addEventListener('error', () => {
  if (!currentJob || !previewViewingOutput) return;
  setPreviewErrorKey('errors.outputPreviewFailed');
  setPreviewElement(currentJob, false, { preserveTime: true, keepError: true });
});
previewModeToggleEl.addEventListener('click', () => {
  if (!currentJob || !hasRenderedOutput(currentJob)) return;
  setPreviewElement(currentJob, !previewViewingOutput, { preserveTime: true });
});
tbody.addEventListener('mousedown', handleSegmentRowMouseDown, true);
waveformWrapEl.addEventListener('mousedown', handleWaveformMouseDown);
waveformWrapEl.addEventListener('mousemove', handleWaveformHover);
waveformWrapEl.addEventListener('mouseleave', handleWaveformLeave);
waveformWrapEl.addEventListener('click', handleWaveformClick);
waveformWrapEl.addEventListener('wheel', handleWaveformWheel, { passive: false });
waveformWrapEl.addEventListener('dblclick', resetWaveformZoom);
togglePlaybackBtn.addEventListener('click', togglePreviewPlayback);
preview.addEventListener('click', togglePreviewPlayback);
toggleMuteBtn.addEventListener('click', togglePreviewMute);
volumeRangeEl.addEventListener('input', () => {
  const value = Math.max(0, Math.min(1, Number(volumeRangeEl.value)));
  preview.volume = value;
  if (value > 0 && preview.muted) preview.muted = false;
  updatePlaybackControls();
});
playbackRateSelect.addEventListener('change', () => {
  preview.playbackRate = Number(playbackRateSelect.value) || 1;
  updatePlaybackControls();
});
toggleFullscreenBtn.addEventListener('click', togglePreviewFullscreen);
preview.addEventListener('play', updatePlaybackControls);
preview.addEventListener('pause', updatePlaybackControls);
preview.addEventListener('ended', updatePlaybackControls);
preview.addEventListener('play', ensureWaveformFollow);
preview.addEventListener('pause', ensureWaveformFollow);
preview.addEventListener('ended', ensureWaveformFollow);
preview.addEventListener('volumechange', updatePlaybackControls);
preview.addEventListener('ratechange', updatePlaybackControls);
preview.addEventListener('durationchange', updatePlaybackClock);
document.addEventListener('fullscreenchange', () => {
  previewFullscreen = document.fullscreenElement === previewFrameEl;
  updatePlaybackControls();
  fitVideoStageToMedia();
});
window.addEventListener('resize', () => {
  applyViewportSidebarPolicy();
  scheduleLayoutFit();
});
if ('ResizeObserver' in window) {
  const layoutObserver = new ResizeObserver(scheduleLayoutFit);
  for (const element of [videoShell, document.querySelector('.content'), document.querySelector('.editor-grid')]) {
    if (element) layoutObserver.observe(element);
  }
}
tbody.addEventListener('input', (event) => {
  syncEditorDirtyFromDOM();
  searchCursor = null;
  if (event.target.classList.contains('text')) {
    const tr = event.target.closest('tr');
    resizeSegmentTextarea(event.target, tr && tr.classList.contains('active'));
  }
  if (event.target.classList.contains('start') || event.target.classList.contains('end')) {
    waveformBaseDirty = true;
    validateEditorSegments();
    refreshWaveformSegments();
    syncActiveSegment(undefined, true);
  }
  else {
    if (event.target.classList.contains('speaker')) {
      renderSpeakerMap(collectSegments());
      updateSegmentActionControls();
    }
    const tr = event.target.closest('tr');
    const rowIndex = tr ? Number(tr.dataset.index) : -1;
    const segments = collectSegments();
    updateSubtitlePreview(segments, rowIndex === activeSegmentIndex ? [rowIndex] : undefined);
  }
});
tbody.addEventListener('change', () => {
  commitPendingEditorHistory();
  syncEditorDirtyFromDOM();
});
tbody.addEventListener('focusout', () => {
  if (editingTableRenderInProgress) return;
  commitPendingEditorHistory();
  syncEditorDirtyFromDOM();
});
speakerMapEl.addEventListener('input', () => {
  syncSpeakerNameInputs();
  renderBatchSpeakerOptions(collectSegments());
  syncEditorDirtyFromDOM();
  updateSubtitlePreview();
});
speakerMapEl.addEventListener('focusout', () => {
  commitPendingEditorHistory();
  syncEditorDirtyFromDOM();
});
tbody.addEventListener('focusin', (event) => {
  const tr = event.target.closest('tr');
  if (!tr || event.target === tr) return;
  const rowIndex = Number(tr.dataset.index);
  setSelectedSegment(rowIndex);
  setActiveSegment(rowIndex, false, [rowIndex]);
  resizeSegmentRow(tr, true);
  updateSubtitlePreview(collectSegments(), [rowIndex]);
});
for (const id of ['fontSize', 'marginV', 'showSpeaker', 'speakerColors']) {
  document.querySelector('#' + id).addEventListener('input', () => {
    syncEditorDirtyFromDOM();
    updateSubtitlePreview();
  });
  document.querySelector('#' + id).addEventListener('change', () => {
    syncEditorDirtyFromDOM();
    updateSubtitlePreview();
  });
}

function isPlaybackShortcutTarget(target) {
  if (!(target instanceof Element)) return false;
  if (target.closest('input, textarea, select, button, a, [contenteditable="true"]')) return false;
  if (target === waveformCanvasEl) return true;
  const row = target.closest('#segments tr');
  return !!row && row.classList.contains('selected');
}

document.addEventListener('keydown', (event) => {
  if (workbench.classList.contains('is-hidden')) return;
  const isSpace = event.key === ' ' || event.code === 'Space';
  if (isSpace && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey) {
    const target = event.target instanceof Element ? event.target : null;
    if (target && isPlaybackShortcutTarget(target)) {
      event.preventDefault();
      if (!event.repeat) togglePreviewPlayback();
      return;
    }
  }
  if (!event.ctrlKey && !event.metaKey) return;
  const key = String(event.key || '').toLowerCase();
  if (key === 'f') {
    event.preventDefault();
    setEditorFindVisible(true);
    return;
  }
  const canvasTarget = event.target instanceof Element ? event.target : null;
  const editingNativeText = canvasTarget && (
    canvasTarget.matches('input, textarea, select')
    || canvasTarget.isContentEditable
    || canvasTarget.closest('input, textarea, select, [contenteditable="true"]')
  );
  if (editingNativeText) return;
  if (key === 'z') {
    event.preventDefault();
    if (event.shiftKey) redoEditor();
    else undoEditor();
  } else if (key === 'y') {
    event.preventDefault();
    redoEditor();
  }
});

async function refreshJobs(options = {}) {
  const sequence = ++refreshJobsSequence;
  const res = await fetch(apiUrl('api/jobs'), { cache: 'no-store' });
  if (!res.ok) return;
  const data = await res.json();
  if (sequence !== refreshJobsSequence) return;
  jobs = data.jobs || [];
  renderJobList();
  if (currentJob) {
    const fresh = jobs.find((job) => job.id === currentJob.id);
    if (fresh) {
      const wasEditable = EDIT_STATES.has(currentJob.status);
      currentJob = fresh;
      if (options.background && wasEditable && EDIT_STATES.has(fresh.status)) {
        updateEditorChrome(fresh);
      } else {
        renderCurrentJob(fresh, { skipSegments: options.skipSegments || editorDirty });
      }
    } else {
      currentJob = null;
      replaceSelectedJobUrl(null);
      showImportView({ clearDraft: true });
    }
  } else if (!options.keepSelection && options.selectLatest) {
    await restoreInitialSelection(options.linkedJobId);
  }
  ensurePolling();
}

function jobDisplayName(job) {
  const name = job && String(job.media_name || '').trim();
  return name || t('common.unknownMedia');
}

function normalizedJobSearch(value) {
  return String(value || '').normalize('NFKC').toLocaleLowerCase(getLocale()).trim();
}

function jobMatchesFilters(job, query, statusFilter) {
  if (statusFilter === 'running' && !RUNNING_STATES.has(job.status)) return false;
  if (
    statusFilter !== 'all'
    && statusFilter !== 'running'
    && job.status !== statusFilter
  ) return false;
  if (!query) return true;
  const searchable = normalizedJobSearch(`${job.media_name || ''} ${job.id || ''}`);
  return searchable.includes(query);
}

function jobTimestampMs(value) {
  const timestamp = Number(value);
  if (!Number.isFinite(timestamp) || timestamp <= 0) return null;
  return timestamp > 1e12 ? timestamp : timestamp * 1000;
}

function jobTimeFormatter(options) {
  const locale = getLocale();
  const cacheKey = `${locale}:${JSON.stringify(options)}`;
  if (!jobTimeFormatterCache.has(cacheKey)) {
    jobTimeFormatterCache.set(cacheKey, new Intl.DateTimeFormat(locale, options));
  }
  return jobTimeFormatterCache.get(cacheKey);
}

function formatJobTimestamp(value, exact = false, compact = false) {
  const timestamp = jobTimestampMs(value);
  if (timestamp == null) return '';
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return '';
  const options = exact
    ? {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      second: '2-digit',
    }
    : compact
      ? {
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      }
      : {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      };
  return jobTimeFormatter(options).format(date);
}

function localizedDurationUnit(kind, value) {
  const formatted = new Intl.NumberFormat(getLocale(), { maximumFractionDigits: 1 }).format(value);
  const singular = Number(value) === 1;
  const singularKey = {
    second: 'duration.oneSecond',
    minute: 'duration.oneMinute',
    hour: 'duration.oneHour',
  }[kind];
  const pluralKey = {
    second: 'duration.seconds',
    minute: 'duration.minutes',
    hour: 'duration.hours',
  }[kind];
  return t(singular ? singularKey : pluralKey, { value: formatted });
}

function formatDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value < 0) return '';
  if (value < 1) return t('duration.underSecond');
  if (value < 60) return localizedDurationUnit('second', value);
  const roundedSeconds = Math.round(value);
  const totalMinutes = Math.floor(roundedSeconds / 60);
  const remainingSeconds = roundedSeconds % 60;
  if (totalMinutes < 60) {
    const minutes = localizedDurationUnit('minute', totalMinutes);
    return remainingSeconds
      ? t('duration.minutesSeconds', {
        minutes,
        seconds: localizedDurationUnit('second', remainingSeconds),
      })
      : minutes;
  }
  const totalHours = Math.floor(totalMinutes / 60);
  const remainingMinutes = totalMinutes % 60;
  const hours = localizedDurationUnit('hour', totalHours);
  return remainingMinutes
    ? t('duration.hoursMinutes', {
      hours,
      minutes: localizedDurationUnit('minute', remainingMinutes),
    })
    : hours;
}

function formatCompactDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value < 0) return '';
  if (value < 1) return t('duration.underSecond');
  if (value < 60) return `${Math.round(value)}${t('duration.secondsShort')}`;
  const total = Math.round(value);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remainingSeconds = total % 60;
  if (hours > 0) {
    return `${hours}${t('duration.hoursShort')}${minutes ? `${minutes}${t('duration.minutesShort')}` : ''}`;
  }
  return `${minutes}${t('duration.minutesShort')}${remainingSeconds ? `${remainingSeconds}${t('duration.secondsShort')}` : ''}`;
}

function jobElapsedSeconds(job) {
  // Older servers may not report live elapsed_sec; derive it from the job
  // timestamps so average speed and the ETA estimate still work.
  const usage = job && job.usage ? job.usage : {};
  const elapsed = usage.elapsed_sec == null ? job && job.elapsed_sec : usage.elapsed_sec;
  if (elapsed != null && Number.isFinite(Number(elapsed)) && Number(elapsed) >= 0) {
    let value = Number(elapsed);
    if (job && RUNNING_STATES.has(job.status)) {
      const updated = jobTimestampMs(job.updated_at);
      if (updated != null) value += Math.max(0, Date.now() - updated) / 1000;
    }
    return value;
  }
  const created = jobTimestampMs(job && job.created_at);
  if (created == null) return null;
  if (job && RUNNING_STATES.has(job.status)) {
    return Math.max(0, Date.now() - created) / 1000;
  }
  const updated = jobTimestampMs(job && job.updated_at);
  if (updated == null || updated < created) return null;
  return (updated - created) / 1000;
}

function jobDurationSeconds(job) {
  return jobElapsedSeconds(job);
}

function jobAverageTokenSpeed(job) {
  const usage = job && job.usage ? job.usage : {};
  if (usage.tokens_per_sec != null) {
    const reported = Number(usage.tokens_per_sec);
    if (Number.isFinite(reported) && reported >= 0) return reported;
  }
  const rawTokens = usage.generated_tokens == null ? job && job.generated_tokens : usage.generated_tokens;
  if (rawTokens == null) return null;
  const tokens = Number(rawTokens);
  if (!Number.isFinite(tokens) || tokens < 0) return null;
  const elapsed = Number(jobElapsedSeconds(job));
  if (!Number.isFinite(elapsed) || elapsed <= 0) return null;
  return tokens / elapsed;
}

function formatTokenSpeed(speed) {
  if (speed == null) return '';
  const value = Number(speed);
  if (!Number.isFinite(value) || value < 0) return '';
  return new Intl.NumberFormat(getLocale(), {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  }).format(value);
}

function jobProgressPercent(job) {
  const value = Number(job && job.progress);
  return Math.round(Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0)) * 100);
}

function jobRemainingSeconds(job) {
  if (!job || !RUNNING_STATES.has(job.status)) return null;
  if (job.eta_sec != null) {
    const value = Number(job.eta_sec);
    if (Number.isFinite(value) && value >= 0) return value;
  }
  return estimateJobRemainingSeconds(job);
}

function estimateJobRemainingSeconds(job) {
  if (!job || !ETA_ESTIMATE_STATES.has(job.status)) return null;
  const progress = Number(job.progress);
  if (!Number.isFinite(progress) || progress <= 0) return null;
  if (progress >= 1) return 0;
  if (job.status === 'transcribing' && progress <= ETA_MIN_TRANSCRIBING_PROGRESS) return null;
  const elapsed = Number(jobElapsedSeconds(job));
  if (!Number.isFinite(elapsed) || elapsed <= 0) return null;
  const remaining = elapsed * (1 - progress) / progress;
  return Number.isFinite(remaining) && remaining >= 0 ? remaining : null;
}

function jobEtaMeta(job) {
  const remainingSeconds = jobRemainingSeconds(job);
  if (remainingSeconds != null) {
    return {
      state: 'ready',
      seconds: remainingSeconds,
      text: t('jobs.etaShort', { duration: formatCompactDuration(remainingSeconds) }),
      title: t('jobs.etaTitle'),
    };
  }
  if (RUNNING_STATES.has(job.status) && ETA_PENDING_STATES.has(job.status)) {
    return {
      state: 'pending',
      seconds: null,
      text: t('jobs.etaPending'),
      title: t('jobs.etaPendingTitle'),
    };
  }
  return null;
}

function sortedVisibleJobs() {
  const query = normalizedJobSearch(jobSearchInput.value);
  const statusFilter = jobStatusFilter.value || 'all';
  const indexed = jobs
    .map((job, index) => ({ job, index }))
    .filter(({ job }) => jobMatchesFilters(job, query, statusFilter));
  const sortMode = jobSortSelect.value || 'updated_desc';
  const nameCollator = new Intl.Collator(getLocale(), { numeric: true, sensitivity: 'base' });
  indexed.sort((left, right) => {
    const a = left.job;
    const b = right.job;
    let difference = 0;
    if (sortMode === 'created_desc') {
      difference = Number(b.created_at || 0) - Number(a.created_at || 0);
    } else if (sortMode === 'name_asc') {
      difference = nameCollator.compare(jobDisplayName(a), jobDisplayName(b));
    } else {
      difference = Number(b.updated_at || 0) - Number(a.updated_at || 0);
    }
    if (difference) return difference;
    const updated = Number(b.updated_at || 0) - Number(a.updated_at || 0);
    if (updated) return updated;
    return left.index - right.index;
  });
  return indexed.map(({ job }) => job);
}

function taskStatusCounts() {
  const counts = Object.fromEntries(TASK_STATUS_SUMMARY_GROUPS.map((group) => [group.key, 0]));
  counts.all = jobs.length;
  for (const job of jobs) {
    if (RUNNING_STATES.has(job.status)) {
      counts.running += 1;
    } else if (Object.prototype.hasOwnProperty.call(counts, job.status) && job.status !== 'all') {
      counts[job.status] += 1;
    }
  }
  return counts;
}

function renderTaskStatusSummary() {
  if (!taskStatusSummaryEl) return;
  const counts = taskStatusCounts();
  taskStatusSummaryEl.innerHTML = TASK_STATUS_SUMMARY_GROUPS.filter((group) => counts[group.key] > 0).map((group) => {
    const label = t(group.labelKey);
    const count = counts[group.key];
    const accessibleLabel = tp('jobs.summary.itemTitle', count, { status: label });
    return `
      <span
        class="status-count ${group.key}"
        role="listitem"
        data-status-count="${group.key}"
        title="${escapeHtml(accessibleLabel)}"
        aria-label="${escapeHtml(accessibleLabel)}"
      ><span class="status-dot" aria-hidden="true"></span><span>${escapeHtml(label)}</span><strong>${count}</strong></span>`;
  }).join('');
}

function renderJobList() {
  const query = normalizedJobSearch(jobSearchInput.value);
  const statusFilter = jobStatusFilter.value || 'all';
  const sortMode = jobSortSelect.value || 'updated_desc';
  renderTaskStatusSummary();
  taskControlsEl.classList.toggle(
    'is-hidden',
    jobs.length <= 3 && !query && statusFilter === 'all' && sortMode === 'updated_desc'
  );
  const visibleJobs = sortedVisibleJobs();
  const filtering = Boolean(query) || statusFilter !== 'all';
  jobCountEl.textContent = filtering
    ? tp('jobs.countFiltered', visibleJobs.length, { total: jobs.length })
    : tp('jobs.count', jobs.length);
  if (!jobs.length) {
    jobListEl.innerHTML = `<div class="task-empty meta">${escapeHtml(t('jobs.empty'))}</div>`;
    return;
  }
  if (!visibleJobs.length) {
    jobListEl.innerHTML = `<div class="task-empty meta">${escapeHtml(t('jobs.noMatches'))}</div>`;
    return;
  }
  jobListEl.innerHTML = visibleJobs.map((job) => {
    const active = currentJob && currentJob.id === job.id ? ' active' : '';
    const canDelete = !RUNNING_STATES.has(job.status);
    const warning = truncationWarning(job);
    const name = jobDisplayName(job);
    const status = statusLabel(job.status);
    const kind = jobMediaKind(job);
    const kindLabel = kind === 'audio'
      ? t('jobs.kindAudio')
      : kind === 'video'
        ? t('jobs.kindVideo')
        : '';
    const updated = formatJobTimestamp(job.updated_at, false, true);
    const exactCreated = formatJobTimestamp(job.created_at, true);
    const exactUpdated = formatJobTimestamp(job.updated_at, true);
    const durationSeconds = jobDurationSeconds(job);
    const duration = formatCompactDuration(durationSeconds);
    const fullDuration = formatDuration(durationSeconds);
    const tokenSpeed = jobAverageTokenSpeed(job);
    const tokenSpeedText = formatTokenSpeed(tokenSpeed);
    const showTokenSpeed = tokenSpeedText !== '' || RUNNING_STATES.has(job.status);
    const etaMeta = jobEtaMeta(job);
    const metaParts = [];
    if (kindLabel) {
      metaParts.push(`<span class="task-kind">${escapeHtml(kindLabel)}</span>`);
    }
    if (updated) {
      metaParts.push(`<span>${escapeHtml(t('jobs.updatedShort', { time: updated }))}</span>`);
    }
    if (duration) {
      metaParts.push(`<span>${escapeHtml(t('jobs.durationShort', { duration }))}</span>`);
    }
    if (etaMeta) {
      metaParts.push(
        `<span class="task-eta${etaMeta.state === 'pending' ? ' pending' : ''}" title="${escapeHtml(etaMeta.title)}">${escapeHtml(etaMeta.text)}</span>`
      );
    }
    if (showTokenSpeed) {
      const speedText = tokenSpeedText
        ? t('jobs.speedShort', { speed: tokenSpeedText })
        : t('jobs.speedPending');
      const speedTitle = tokenSpeedText
        ? t('jobs.speedTitle', { speed: tokenSpeedText })
        : t('jobs.speedPendingTitle');
      metaParts.push(
        `<span class="task-speed" title="${escapeHtml(speedTitle)}">${escapeHtml(speedText)}</span>`
      );
    }
    const cardTitle = [
      name,
      t('jobs.createdTime', { time: exactCreated }),
      t('jobs.updatedTime', { time: exactUpdated }),
      fullDuration ? t('jobs.processingDuration', { duration: fullDuration }) : '',
      etaMeta ? t('jobs.etaTitle') : '',
      tokenUsageSummary(job),
      job.error ? localizedJobError(job.error) : '',
    ].filter(Boolean).join('\n');
    const cardLabel = t('jobs.cardLabel', { name, status });
    return `
      <div
        class="task-item${active}"
        data-job-id="${escapeHtml(job.id)}"
        role="button"
        tabindex="0"
        title="${escapeHtml(cardTitle)}"
        aria-label="${escapeHtml(cardLabel)}"
      >
        <div class="task-row">
          <div class="task-name" title="${escapeHtml(name)}">${escapeHtml(name)}</div>
          <span class="${statusClass(job.status)}">${escapeHtml(status)}</span>
          ${canDelete ? `<button class="task-delete" type="button" data-delete-id="${escapeHtml(job.id)}" aria-label="${escapeHtml(t('actions.deleteJob'))}">&times;</button>` : ''}
        </div>
        ${warning ? `<div class="warning">${escapeHtml(warning)}</div>` : ''}
        ${metaParts.length ? `<div class="task-time meta">${metaParts.join('')}</div>` : ''}
      </div>`;
  }).join('');
}

async function restoreInitialSelection(linkedJobId) {
  if (linkedJobId) {
    const linkedJobExists = jobs.some((job) => job.id === linkedJobId);
    if (linkedJobExists) {
      return selectJob(linkedJobId, {
        syncUrl: false,
        fallbackOnMissing: true,
      });
    }
    replaceSelectedJobUrl(null);
  }
  if (jobs.length) return selectJob(jobs[0].id);
  return false;
}

async function recoverFromMissingJob() {
  currentJob = null;
  replaceSelectedJobUrl(null);
  await refreshJobs({ keepSelection: true });
  if (jobs.length) return selectJob(jobs[0].id);
  showImportView({ clearDraft: true });
  return false;
}

async function selectJob(jobId, options = {}) {
  pausePreviewForJobSwitch(jobId);
  const local = jobs.find((job) => job.id === jobId);
  currentJob = local || currentJob;
  renderJobList();
  const res = await fetch(apiUrl(`api/jobs/${jobId}`), { cache: 'no-store' });
  if (!res.ok) {
    if (res.status === 404 && options.fallbackOnMissing) {
      return recoverFromMissingJob();
    }
    await refreshJobs();
    replaceSelectedJobUrl(currentJob ? currentJob.id : null);
    return false;
  }
  currentJob = await res.json();
  renderCurrentJob(currentJob);
  if (options.syncUrl !== false) replaceSelectedJobUrl(currentJob.id);
  return true;
}

async function selectJobFromUser(jobId) {
  if (currentJob && currentJob.id === jobId) {
    replaceSelectedJobUrl(jobId);
    return;
  }
  if (!confirmDiscardUnsavedChanges()) return;
  setEditorDirty(false);
  await selectJob(jobId, { fallbackOnMissing: true });
}

async function restoreSelectionFromUrl() {
  const linkedJobId = selectedJobIdFromUrl();
  if ((currentJob && currentJob.id || null) === linkedJobId) return;
  if (!confirmDiscardUnsavedChanges()) {
    replaceSelectedJobUrl(currentJob ? currentJob.id : null);
    return;
  }
  setEditorDirty(false);
  if (!linkedJobId) {
    showImportView({ clearDraft: true });
    return;
  }
  await selectJob(linkedJobId, {
    syncUrl: false,
    fallbackOnMissing: true,
  });
}

function renderCurrentJob(job, options = {}) {
  renderJobList();
  if (EDIT_STATES.has(job.status)) showEditor(job, options);
  else showProcessing(job);
}

function showImportView(options = {}) {
  const clearDraft = options.clearDraft === true;
  pausePreviewForJobSwitch(null);
  if (clearDraft) {
    resetImportMode();
    fileInput.value = '';
    renderSelectedFileInfo(null);
  }
  currentJob = null;
  replaceSelectedJobUrl(null);
  setEditorDirty(false);
  stopWaveformFollow();
  clearEditorHistory();
  if (!options.preserveError) clearImportError();
  setVisible(importView);
  renderJobList();
  updateUploadButtonState();
}

function openImportViewFromUser() {
  if (!confirmDiscardUnsavedChanges()) return;
  showImportView({ clearDraft: true });
}

function resetImportMode() {
  rerunDraftJob = null;
  speakerReidInput.checked = Boolean(runtimeInference.speaker_reid);
  importTitleEl.textContent = t('actions.importMedia');
  rerunSourceEl.textContent = '';
  fileInput.disabled = false;
  uploadBtn.textContent = t('actions.startTranscription');
}

function updateUploadButtonState() {
  const hasDraft = Boolean(rerunDraftJob || fileInput.files[0]);
  uploadBtn.disabled = Boolean(activeSubmission) || !hasDraft;
}

function formatFileSize(bytes) {
  const size = Number(bytes || 0);
  if (!Number.isFinite(size) || size <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const unitIndex = Math.min(Math.floor(Math.log(size) / Math.log(1024)), units.length - 1);
  const value = size / (1024 ** unitIndex);
  const maximumFractionDigits = unitIndex === 0 ? 0 : value >= 100 ? 0 : 1;
  const formatted = new Intl.NumberFormat(getLocale(), { maximumFractionDigits }).format(value);
  return `${formatted} ${units[unitIndex]}`;
}

function renderSelectedFileInfo(file) {
  if (!file) {
    selectedFileInfoEl.textContent = t('fields.noFile');
    return;
  }
  selectedFileInfoEl.textContent = t('fields.fileDetails', {
    name: file.name || t('common.unknownMedia'),
    size: formatFileSize(file.size),
    type: file.type || t('fields.unknownFileType'),
  });
}

function handleFileSelection() {
  if (rerunDraftJob) resetImportMode();
  const file = fileInput.files[0];
  renderSelectedFileInfo(file);
  if (file) {
    clearImportError();
    pausePreviewForJobSwitch(null);
    previewViewingOutput = false;
    previewToolbarEl.classList.add('is-hidden');
    previewModeToggleEl.classList.add('is-hidden');
    clearPreviewError();
    stopPreviewSync();
    preview.dataset.jobId = '';
    preview.dataset.mode = 'source';
    preview.src = URL.createObjectURL(file);
    resetVideoStage();
  }
  updateUploadButtonState();
}

function canDropMedia() {
  return !activeSubmission && !rerunDraftJob && !fileInput.disabled;
}

function handleDropDragEnter(event) {
  handleDropDragOver(event);
}

function handleDropDragOver(event) {
  if (!canDropMedia()) return;
  event.preventDefault();
  if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
  dropZoneEl.classList.add('is-dragging');
}

function handleDropDragLeave(event) {
  if (event.relatedTarget && dropZoneEl.contains(event.relatedTarget)) return;
  dropZoneEl.classList.remove('is-dragging');
}

function handleFileDrop(event) {
  if (!canDropMedia()) return;
  event.preventDefault();
  dropZoneEl.classList.remove('is-dragging');
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (!file) return;
  try {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    fileInput.files = transfer.files;
    handleFileSelection();
  } catch (err) {
    setImportError(null, 'errors.fileSelectionFailed');
  }
}

function showProcessingPlaceholder(name, kind) {
  currentJob = null;
  processTitleEl.textContent = t('processing.creating');
  processNameEl.textContent = name;
  processMetaEl.textContent = kind === 'upload'
    ? t('processing.uploadProgress', { percent: 0 })
    : t('processing.startingRerun');
  setProcessProgress(0);
  processErrorEl.textContent = '';
  cancelCurrentBtn.hidden = true;
  cancelCurrentBtn.disabled = true;
  rerunFromProcessingBtn.hidden = true;
  cancelUploadBtn.classList.toggle('is-hidden', kind !== 'upload');
  cancelUploadBtn.disabled = kind !== 'upload';
  deleteCurrentBtn.classList.add('is-hidden');
  openNewBtn.classList.add('is-hidden');
  setVisible(processingView);
}

function setProcessProgress(percent) {
  const value = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
  processBarEl.style.width = `${value}%`;
  processProgressEl.setAttribute('aria-valuenow', String(value));
  processProgressEl.setAttribute('aria-valuetext', `${value}%`);
}

function localizedJobError(error) {
  const detail = String(error || '');
  if (!detail) return '';
  if (detail === 'Interrupted by previous server shutdown.') {
    return t('jobs.error.interruptedServer');
  }
  const renderError = detail.match(/^Render failed:\s*(.*)$/is);
  if (renderError) {
    return t('jobs.error.renderFailed', { detail: renderError[1] || detail });
  }
  if (detail === 'Media file is missing.') {
    return t('jobs.error.mediaMissing');
  }
  if (/^Media file does not exist:/i.test(detail)) {
    return t('jobs.error.mediaFile', { detail });
  }
  if (/CUDA out of memory|OutOfMemory(?:Error)?|not enough memory/i.test(detail)) {
    return t('jobs.error.outOfMemory', { detail });
  }
  if (/Failed to connect to vLLM|vLLM request failed/i.test(detail)) {
    return t('jobs.error.modelService', { detail });
  }
  if (/Prompt\/audio sequence exceeds max_length|context length|maximum context length/i.test(detail)) {
    return t('jobs.error.contextOverflow', { detail });
  }
  if (
    /(?:model|processor|checkpoint).*(?:not found|does not exist|could not be found|failed to load)/i.test(detail)
    || /(?:failed to load|could not load).*(?:model|processor|checkpoint)/i.test(detail)
  ) {
    return t('jobs.error.modelLoadFailed', { detail });
  }
  if (/No audio stream found|No decodable audio|Unable to decode audio|ffmpeg.*not available/i.test(detail)) {
    return t('jobs.error.audioProcessingFailed', { detail });
  }
  if (
    /FileNotFoundError|No such file or directory/i.test(detail)
    || /(?:media|file|path).*(?:not found|does not exist)/i.test(detail)
  ) {
    return t('jobs.error.fileFailed', { detail });
  }
  return t('jobs.error.generic', { detail });
}

function showProcessing(job) {
  const running = RUNNING_STATES.has(job.status);
  const rerunnable = job.status === 'failed' || job.status === 'cancelled';
  const percent = jobProgressPercent(job);
  processTitleEl.textContent = t(
    job.status === 'failed'
      ? 'processing.failed'
      : job.status === 'cancelled'
        ? 'processing.cancelled'
        : statusLabel(job.status)
  );
  processNameEl.textContent = jobDisplayName(job);
  processMetaEl.textContent = job.status === 'cancelled'
    ? t('processing.cancelledDetail')
    : t('processing.summary', { percent, detail: jobSummary(job) });
  const remainingSeconds = jobRemainingSeconds(job);
  if (!running) {
    processEtaEl.textContent = '';
    processEtaEl.title = '';
    processEtaEl.classList.add('is-hidden');
  } else if (remainingSeconds != null) {
    processEtaEl.textContent = t('processing.eta', {
      duration: formatDuration(remainingSeconds),
    });
    processEtaEl.title = t('jobs.etaTitle');
    processEtaEl.classList.remove('is-hidden');
  } else if (ETA_PENDING_STATES.has(job.status)) {
    processEtaEl.textContent = t('processing.etaPending');
    processEtaEl.title = t('jobs.etaPendingTitle');
    processEtaEl.classList.remove('is-hidden');
  } else {
    processEtaEl.textContent = '';
    processEtaEl.title = '';
    processEtaEl.classList.add('is-hidden');
  }
  setProcessProgress(percent);
  processErrorEl.textContent = job.status === 'cancelled'
    ? ''
    : localizedJobError(job.error) || truncationWarning(job);
  cancelUploadBtn.classList.add('is-hidden');
  cancelUploadBtn.disabled = true;
  deleteCurrentBtn.classList.remove('is-hidden');
  openNewBtn.classList.remove('is-hidden');
  deleteCurrentBtn.disabled = running;
  cancelCurrentBtn.hidden = !running;
  cancelCurrentBtn.disabled = !running;
  cancelCurrentBtn.textContent = t('actions.cancelJob');
  rerunFromProcessingBtn.hidden = !rerunnable;
  rerunFromProcessingBtn.disabled = !rerunnable;
  rerunFromProcessingBtn.textContent = t('actions.rerun');
  setVisible(processingView);
}

async function showEditor(job, options = {}) {
  applySubtitleStyle(job.subtitle_style || {});
  syncPreviewMode(job);
  updateEditorChrome(job);
  setVisible(workbench);
  renderDownloads(job.status);
  void loadWaveform(job);
  if (!options.skipSegments) await loadSegments(job.id);
  fitVideoStageToMedia();
}

function hasRenderedOutput(job) {
  return !!(
    job
    && job.status === 'done'
    && job.files
    && job.files.mp4_available
  );
}

function previewUrl(job, outputMode) {
  if (!outputMode) return apiUrl(`api/jobs/${job.id}/media`);
  const version = encodeURIComponent(job.updated_at || Date.now());
  return apiUrl(`api/jobs/${job.id}/output`) + `?v=${version}`;
}

function clearPreviewError() {
  previewErrorKey = '';
  renderPreviewError();
}

function setPreviewErrorKey(key) {
  previewErrorKey = key;
  renderPreviewError();
}

function renderPreviewError() {
  previewErrorEl.textContent = previewErrorKey ? t(previewErrorKey) : '';
  previewErrorEl.classList.toggle('is-hidden', !previewErrorKey);
}

function updatePreviewModeControls(job) {
  const canViewOutput = hasRenderedOutput(job);
  previewToolbarEl.classList.toggle('is-hidden', !canViewOutput);
  previewModeToggleEl.classList.toggle('is-hidden', !canViewOutput);
  previewModeToggleEl.disabled = !canViewOutput;
  previewModeToggleEl.textContent = previewViewingOutput
    ? t('actions.showSource')
    : t('actions.showOutput');
  if (previewViewingOutput) {
    subtitleOverlay.classList.remove('visible');
    subtitleOverlay.replaceChildren();
  }
}

function setPreviewElement(job, outputMode, options = {}) {
  const nextOutputMode = !!(outputMode && hasRenderedOutput(job));
  const restoreTime = options.preserveTime ? Number(preview.currentTime || 0) : 0;
  if (!preview.paused) preview.pause();
  stopWaveformFollow();
  stopPreviewSync();
  if (restoreTime > 0) {
    preview.addEventListener('loadedmetadata', () => {
      try {
        preview.currentTime = restoreTime;
      } catch (err) {}
    }, { once: true });
  }
  previewViewingOutput = nextOutputMode;
  preview.dataset.jobId = job.id;
  preview.dataset.mode = nextOutputMode ? 'output' : 'source';
  preview.src = previewUrl(job, nextOutputMode);
  preview.load();
  resetVideoStage();
  if (!options.keepError) clearPreviewError();
  updatePreviewModeControls(job);
  updateSubtitlePreview();
  updatePlaybackControls();
}

function pausePreviewForJobSwitch(nextJobId) {
  const previewJobId = preview.dataset.jobId || (currentJob && currentJob.id) || null;
  if (nextJobId && previewJobId === nextJobId) return;
  stopPreviewSync();
  if (!preview.paused) {
    try {
      preview.pause();
    } catch (err) {}
  }
  updatePlaybackControls();
}

function syncPreviewMode(job) {
  if (preview.dataset.jobId !== job.id) {
    setPreviewElement(job, false);
    return;
  }
  if (previewViewingOutput && !hasRenderedOutput(job)) {
    setPreviewElement(job, false, { preserveTime: true });
    return;
  }
  updatePreviewModeControls(job);
}

function updateEditorChrome(job, options = {}) {
  selectedNameEl.textContent = jobDisplayName(job);
  selectedNameEl.title = job.media_name || '';
  taskStatusEl.textContent = statusLabel(job.status);
  taskStatusEl.className = statusClass(job.status);
  taskUsageEl.textContent = tokenUsageSummary(job);
  taskParamsEl.textContent = parameterSummary(job);
  if (!options.preserveNotice) {
    if (job.error) setJobErrorNotice(job.error, 'error');
    else if (truncationWarning(job)) setTaskNoticeKey('notice.truncatedShort', 'warning');
    else setTaskNotice('', '');
  }
  updateBurnAction(job);
  syncPreviewMode(job);
  cancelRenderBtn.hidden = job.status !== 'rendering';
  cancelRenderBtn.disabled = job.status !== 'rendering';
  cancelRenderBtn.textContent = t('actions.cancelBurn');
  updateRerunAction(job);
  setSaveState(editorDirty ? 'dirty' : 'saved', editorDirty ? 'save.dirty' : 'save.saved');
  renderDownloads(job.status);
}

function setTaskNotice(message, kind) {
  taskNoticeDescriptor = message ? { message, kind: kind || '' } : null;
  renderTaskNotice();
}

function setJobErrorNotice(detail, kind = 'error') {
  taskNoticeDescriptor = detail ? { jobError: detail, kind } : null;
  renderTaskNotice();
}

function setTaskNoticeKey(messageKey, kind, params = {}) {
  taskNoticeDescriptor = { messageKey, params, kind: kind || '' };
  renderTaskNotice();
}

function setLocalizedTaskNotice(data, fallbackKey, kind = 'error') {
  taskNoticeDescriptor = { data, fallbackKey, kind };
  renderTaskNotice();
}

function renderTaskNotice() {
  const descriptor = taskNoticeDescriptor;
  const message = !descriptor
    ? ''
    : descriptor.messageKey
      ? t(descriptor.messageKey, descriptor.params)
      : descriptor.jobError
        ? localizedJobError(descriptor.jobError)
        : descriptor.fallbackKey
          ? localizedError(descriptor.data, descriptor.fallbackKey)
          : descriptor.message;
  taskNoticeEl.textContent = message || '';
  taskNoticeEl.className = 'task-notice ' + (descriptor ? descriptor.kind : '');
  taskNoticeEl.classList.toggle('is-hidden', !message);
}

function updateRerunAction(job) {
  rerunBtn.disabled = RUNNING_STATES.has(job.status);
  rerunBtn.textContent = t('actions.rerun');
}

function showRerunDraft(job) {
  pausePreviewForJobSwitch(null);
  const usage = job.usage || {};
  const inference = job.inference || {};
  const currentMax = Number(usage.max_new_tokens || inference.max_new_tokens || 0);
  rerunDraftJob = job;
  currentJob = null;
  replaceSelectedJobUrl(null);
  importTitleEl.textContent = t('rerun.title');
  fileInput.value = '';
  fileInput.disabled = true;
  rerunSourceEl.textContent = t('rerun.source', { name: jobDisplayName(job) });
  promptInput.value = inference.prompt || '';
  maxNewTokensInput.value = usage.possibly_truncated && currentMax > 0
    ? Math.max(currentMax * 2, currentMax + 512)
    : currentMax || '';
  maxLenInput.value = inference.max_length || '';
  windowSecondsInput.value = inference.window_seconds || 180;
  overlapSecondsInput.value = inference.overlap_seconds != null ? inference.overlap_seconds : 30;
  speakerReidInput.checked = Boolean(inference.speaker_reid);
  decodingSelect.value = inference.decoding || 'greedy';
  temperatureInput.value = inference.temperature == null ? '1.0' : inference.temperature;
  updateDecodingControls();
  advancedDetails.open = true;
  uploadBtn.textContent = t('actions.startRerun');
  renderSelectedFileInfo(null);
  clearImportError();
  setVisible(importView);
  renderJobList();
  updateUploadButtonState();
}

function submissionFallbackKey(kind) {
  return kind === 'upload' ? 'errors.uploadFailed' : 'errors.rerunFailed';
}

function makeAbortError() {
  const error = new Error('Submission aborted');
  error.name = 'AbortError';
  return error;
}

function beginSubmission(kind, name) {
  const submission = {
    kind,
    cancelled: false,
    committing: false,
    xhr: null,
    progressPercent: 0,
  };
  activeSubmission = submission;
  newTaskBtn.disabled = true;
  uploadBtn.disabled = true;
  clearImportError();
  showProcessingPlaceholder(name, kind);
  return submission;
}

function restoreSubmissionControls() {
  newTaskBtn.disabled = false;
  cancelUploadBtn.disabled = true;
  cancelUploadBtn.classList.add('is-hidden');
  updateUploadButtonState();
}

function finishSubmissionSuccess(submission) {
  if (activeSubmission !== submission) return;
  activeSubmission = null;
  restoreSubmissionControls();
}

function finishSubmissionFailure(submission, error, kind) {
  if (activeSubmission !== submission) return;
  activeSubmission = null;
  const cancelled = submission.cancelled || (error && error.name === 'AbortError');
  if (cancelled && kind === 'upload') {
    setImportError(null, 'notice.uploadCancelled', 'notice');
  } else {
    setImportError(
      error && error.data ? error.data : null,
      error && error.fallbackKey ? error.fallbackKey : submissionFallbackKey(kind)
    );
  }
  showImportView({ clearDraft: false, preserveError: true });
  restoreSubmissionControls();
}

function runSubmission(starter, kind) {
  void starter().catch((error) => {
    const submission = activeSubmission;
    if (submission && submission.kind === kind) {
      finishSubmissionFailure(submission, error, kind);
      return;
    }
    setImportError(
      error && error.data ? error.data : null,
      error && error.fallbackKey ? error.fallbackKey : submissionFallbackKey(kind)
    );
    showImportView({ clearDraft: false, preserveError: true });
    restoreSubmissionControls();
  });
}

function cancelActiveUpload() {
  const submission = activeSubmission;
  if (!submission || submission.kind !== 'upload' || submission.committing) return;
  submission.cancelled = true;
  cancelUploadBtn.disabled = true;
  const xhr = submission.xhr;
  if (!xhr || xhr.readyState === XMLHttpRequest.DONE) {
    finishSubmissionFailure(submission, makeAbortError(), 'upload');
    return;
  }
  xhr.abort();
}

function updateUploadProgress(submission, fraction) {
  if (activeSubmission !== submission || submission.kind !== 'upload') return;
  const percent = Math.max(0, Math.min(100, fraction * 100));
  submission.progressPercent = percent;
  processMetaEl.textContent = t('processing.uploadProgress', { percent: Math.round(percent) });
  setProcessProgress(percent);
}

function requestJsonWithXhr(options) {
  return new Promise((resolve, reject) => {
    const { submission, fallbackKey } = options;
    const xhr = new XMLHttpRequest();
    submission.xhr = xhr;
    xhr.open(options.method || 'POST', options.url);
    xhr.timeout = REQUEST_TIMEOUT_MS;
    for (const [name, value] of Object.entries(options.headers || {})) {
      xhr.setRequestHeader(name, value);
    }

    if (options.onUploadProgress) {
      xhr.upload.addEventListener('progress', (event) => {
        if (!event.lengthComputable || event.total <= 0) return;
        options.onUploadProgress(event.loaded / event.total);
      });
      xhr.upload.addEventListener('load', () => options.onUploadProgress(1));
    }

    xhr.addEventListener('load', () => {
      let data = null;
      if (xhr.responseText) {
        try {
          data = JSON.parse(xhr.responseText);
        } catch (err) {
          const key = xhr.status >= 200 && xhr.status < 300
            ? 'errors.invalidResponse'
            : fallbackKey;
          reject(new SubmissionError(key));
          return;
        }
      }
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new SubmissionError(fallbackKey, data));
        return;
      }
      if (!data || typeof data !== 'object' || Array.isArray(data) || !data.id) {
        reject(new SubmissionError('errors.invalidResponse'));
        return;
      }
      resolve(data);
    });
    xhr.addEventListener('abort', () => reject(makeAbortError()));
    xhr.addEventListener('error', () => reject(new SubmissionError('errors.connectionFailed')));
    xhr.addEventListener('timeout', () => reject(new SubmissionError('errors.requestTimedOut')));

    try {
      xhr.send(options.body);
    } catch (err) {
      reject(err);
    }
  });
}

function collectUploadForm(file) {
  const form = new FormData();
  form.append('file', file);
  form.append('prompt', promptInput.value);
  if (maxNewTokensInput.value) form.append('max_new_tokens', maxNewTokensInput.value);
  if (maxLenInput.value) form.append('max_len', maxLenInput.value);
  if (windowSecondsInput.value) form.append('window_seconds', windowSecondsInput.value);
  if (overlapSecondsInput.value) form.append('overlap_seconds', overlapSecondsInput.value);
  form.append('speaker_reid', speakerReidInput.checked ? 'true' : 'false');
  form.append('decoding', decodingSelect.value);
  if (temperatureInput.value) form.append('temperature', temperatureInput.value);
  return form;
}

async function enterCreatedJob(job) {
  currentJob = job;
  jobs = [job, ...jobs.filter((item) => item.id !== job.id)];
  replaceSelectedJobUrl(job.id);
  renderJobList();
  if (EDIT_STATES.has(job.status)) await showEditor(job);
  else showProcessing(job);
  resetImportMode();
  fileInput.value = '';
  renderSelectedFileInfo(null);
  ensurePolling();
  void refreshJobs({ keepSelection: true }).catch(() => {});
}

async function startUploadDraft() {
  if (activeSubmission) return;
  const file = fileInput.files[0];
  if (!file) return;
  const form = collectUploadForm(file);
  const submission = beginSubmission('upload', file.name);
  let failure = null;
  try {
    const job = await requestJsonWithXhr({
      url: apiUrl('api/jobs'),
      body: form,
      submission,
      fallbackKey: 'errors.uploadFailed',
      onUploadProgress: (fraction) => updateUploadProgress(submission, fraction),
    });
    if (activeSubmission !== submission || submission.cancelled) throw makeAbortError();
    submission.committing = true;
    cancelUploadBtn.disabled = true;
    await enterCreatedJob(job);
  } catch (error) {
    failure = error;
  } finally {
    if (failure) finishSubmissionFailure(submission, failure, 'upload');
    else finishSubmissionSuccess(submission);
  }
}

function openRerunDraftFromUser(job) {
  if (!confirmDiscardUnsavedChanges()) return;
  showRerunDraft(job);
  setEditorDirty(false);
}

async function startRerunDraft() {
  if (activeSubmission || !rerunDraftJob) return;
  const source = rerunDraftJob;
  const payload = {
    prompt: promptInput.value,
    max_new_tokens: Number(maxNewTokensInput.value || 0),
    max_len: Number(maxLenInput.value || 0),
    window_seconds: Number(windowSecondsInput.value || 180),
    overlap_seconds: overlapSecondsInput.value === '' ? 30 : Number(overlapSecondsInput.value),
    speaker_reid: speakerReidInput.checked,
    decoding: decodingSelect.value,
  };
  if (temperatureInput.value) payload.temperature = Number(temperatureInput.value);
  const submission = beginSubmission('rerun', jobDisplayName(source));
  let failure = null;
  try {
    const job = await requestJsonWithXhr({
      url: apiUrl(`api/jobs/${source.id}/rerun`),
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      submission,
      fallbackKey: 'errors.rerunFailed',
    });
    if (activeSubmission !== submission) throw makeAbortError();
    submission.committing = true;
    await enterCreatedJob(job);
  } catch (error) {
    failure = error;
  } finally {
    if (failure) finishSubmissionFailure(submission, failure, 'rerun');
    else finishSubmissionSuccess(submission);
  }
}

function setVisible(view) {
  importView.classList.toggle('is-hidden', view !== importView);
  processingView.classList.toggle('is-hidden', view !== processingView);
  workbench.classList.toggle('is-hidden', view !== workbench);
}

async function deleteJob(jobId) {
  const job = jobs.find((item) => item.id === jobId);
  if (job && RUNNING_STATES.has(job.status)) return;
  const targetJob = job || (currentJob && currentJob.id === jobId ? currentJob : null);
  const name = targetJob ? jobDisplayName(targetJob) : jobId || t('common.unknownMedia');
  const hasUnsavedChanges = currentJob && currentJob.id === jobId && editorDirty;
  const messageKey = hasUnsavedChanges
    ? 'confirm.deleteJobWithUnsavedChanges'
    : 'confirm.deleteJob';
  if (!window.confirm(t(messageKey, { name }))) return;
  const res = await fetch(apiUrl(`api/jobs/${jobId}`), { method: 'DELETE' });
  if (!res.ok) return;
  waveformCache.delete(jobId);
  if (currentJob && currentJob.id === jobId) {
    currentJob = null;
    stopPreviewSync();
    stopWaveformFollow();
    previewViewingOutput = false;
    preview.removeAttribute('src');
    preview.removeAttribute('data-job-id');
    preview.removeAttribute('data-mode');
    preview.load();
    previewToolbarEl.classList.add('is-hidden');
    previewModeToggleEl.classList.add('is-hidden');
    clearPreviewError();
    updatePlaybackControls();
    waveformRequestSequence += 1;
    waveformData = null;
    waveformJobId = null;
    waveformHoverRatio = null;
    waveformTooltipEl.classList.add('is-hidden');
    setWaveformStatusKey('');
    tbody.innerHTML = '';
    downloads.innerHTML = '';
    setEditorDirty(false);
    clearEditorHistory();
    showImportView({ clearDraft: true });
  }
  await refreshJobs({ keepSelection: true });
}

async function cancelJob(jobId, button) {
  if (!currentJob || currentJob.id !== jobId || !RUNNING_STATES.has(currentJob.status)) return false;
  if (editorDirty && !confirmDiscardUnsavedChanges()) return false;
  button.disabled = true;
  processErrorEl.textContent = '';
  try {
    const res = await fetch(apiUrl(`api/jobs/${jobId}/cancel`), { method: 'POST' });
    const data = await res.json();
    if (!res.ok) {
      const message = localizedError(data, 'errors.cancelFailed');
      await refreshJobs({ keepSelection: true });
      if (!currentJob) {
        setImportError(data, 'errors.cancelFailed');
      } else if (!workbench.classList.contains('is-hidden')) {
        setLocalizedTaskNotice(data, 'errors.cancelFailed');
      } else {
        processErrorEl.textContent = message;
      }
      button.disabled = false;
      return false;
    }
    if (editorDirty) setEditorDirty(false);
    currentJob = data;
    renderCurrentJob(data);
    await refreshJobs({ keepSelection: true });
    return true;
  } catch (err) {
    processErrorEl.textContent = t('errors.cancelFailed');
    if (!workbench.classList.contains('is-hidden')) {
      setTaskNoticeKey('errors.cancelFailed', 'error');
    }
    button.disabled = false;
    return false;
  }
}

async function saveSegments() {
  if (!currentJob) return false;
  commitPendingEditorHistory();
  syncEditorDirtyFromDOM();
  if (!validateEditorSegments({ focusFirst: true })) {
    setTaskNoticeKey('validation.saveBlocked', 'error');
    setSaveState('error', 'save.invalid');
    saveBtn.disabled = false;
    return false;
  }
  if (!editorDirty) return true;
  setSaveState('saving', 'save.saving');
  const segments = collectSegments();
  try {
    const res = await fetch(apiUrl(`api/jobs/${currentJob.id}/segments`), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments, style: collectSubtitleStyle() })
    });
    const data = await res.json();
    if (!res.ok) {
      setLocalizedTaskNotice(data, 'errors.saveFailed');
      setSaveState('error', 'save.failed');
      saveBtn.disabled = false;
      return false;
    }
    setTaskNotice('', '');
    renderSegments(data.segments, { syncSpeakerNames: false });
    setEditorDirty(false);
    saveStatusEl.textContent = t('save.saved');
    saveStatusTimer = setTimeout(() => {
      if (!editorDirty) saveStatusEl.textContent = t('save.saved');
    }, 1200);
    await selectJob(currentJob.id);
    return true;
  } catch (err) {
    setTaskNoticeKey('save.failedWithDetail', 'error', { detail: err.message });
    setSaveState('error', 'save.failed');
    saveBtn.disabled = false;
    return false;
  }
}

async function loadSegments(jobId) {
  clearEditorHistory();
  const res = await fetch(apiUrl(`api/jobs/${jobId}/segments`));
  const data = await res.json();
  renderSegments(data.segments || [], { syncSpeakerNames: false });
  setEditorDirty(false);
  resetEditorHistory();
}

function ensurePolling() {
  const shouldPoll = jobs.some((job) => RUNNING_STATES.has(job.status));
  if (shouldPoll && !pollTimer) pollTimer = setInterval(() => refreshJobs({ keepSelection: true, background: true }), 1500);
  if (!shouldPoll && pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function collectSubtitleStyle() {
  return {
    font_size: Number(document.querySelector('#fontSize').value || 48),
    margin_v: Number(document.querySelector('#marginV').value || 56),
    show_speaker: document.querySelector('#showSpeaker').value === 'true',
    speaker_colors: document.querySelector('#speakerColors').value === 'true',
    speaker_names: collectSpeakerNames()
  };
}

function applySubtitleStyle(style) {
  if (!style || editorDirty) return;
  if (style.font_size != null) document.querySelector('#fontSize').value = style.font_size;
  if (style.margin_v != null) document.querySelector('#marginV').value = style.margin_v;
  if (style.show_speaker != null) document.querySelector('#showSpeaker').value = String(!!style.show_speaker);
  if (style.speaker_colors != null) document.querySelector('#speakerColors').value = String(!!style.speaker_colors);
  speakerNameMap = {};
  speakerMapEl.innerHTML = '';
  const names = style.speaker_names || {};
  for (const [speaker, name] of Object.entries(names)) {
    if (String(name).trim()) speakerNameMap[String(speaker)] = String(name).trim();
  }
}

function collectSpeakerNames() {
  const names = {};
  for (const input of speakerMapEl.querySelectorAll('input[data-speaker]')) {
    const speaker = input.dataset.speaker || '';
    const name = input.value.trim();
    if (speaker && name) names[speaker] = name;
  }
  return names;
}

function syncSpeakerNameInputs() {
  for (const input of speakerMapEl.querySelectorAll('input[data-speaker]')) {
    const speaker = input.dataset.speaker || '';
    if (!speaker) continue;
    const name = input.value.trim();
    if (name) speakerNameMap[speaker] = name;
    else delete speakerNameMap[speaker];
  }
}

function renderSpeakerMap(segments, options = {}) {
  if (options.syncSpeakerNames !== false) syncSpeakerNameInputs();
  const speakers = [...new Set(segments.map((segment) => segment.speaker).filter(Boolean))].sort();
  if (!speakers.length) {
    speakerMapEl.innerHTML = `<div class="meta">${escapeHtml(t('speaker.none'))}</div>`;
    renderBatchSpeakerOptions(segments);
    updateSegmentActionControls();
    return;
  }
  speakerMapEl.innerHTML = speakers.map((speaker) => {
    const name = speakerNameMap[speaker] || '';
    return `
      <div class="speaker-map-row">
        <div class="speaker-tag">${escapeHtml(speaker)}</div>
        <input type="text" data-speaker="${escapeHtml(speaker)}" value="${escapeHtml(name)}" placeholder="${escapeHtml(t('speaker.displayName'))}">
      </div>`;
  }).join('');
  renderBatchSpeakerOptions(segments);
  updateSegmentActionControls();
}

function renderBatchSpeakerOptions(segments) {
  const selected = batchSpeakerTarget.value;
  const speakers = [...new Set(segments.map((segment) => segment.speaker).filter(Boolean))].sort();
  batchSpeakerTarget.replaceChildren();
  for (const speaker of speakers) {
    const option = document.createElement('option');
    const name = speakerNameMap[speaker] || '';
    option.value = speaker;
    option.textContent = name && name !== speaker ? `${speaker} · ${name}` : speaker;
    batchSpeakerTarget.appendChild(option);
  }
  if (speakers.includes(selected)) batchSpeakerTarget.value = selected;
  else if (speakers.length) batchSpeakerTarget.value = speakers[0];
}

function speakerDisplayName(speaker) {
  const names = collectSpeakerNames();
  return names[speaker] || speakerNameMap[speaker] || speaker;
}

function renderSegments(segments, options = {}) {
  cancelSegmentBoxSelection();
  cancelWaveformDrag();
  waveformBaseDirty = true;
  refreshWaveformSegments(segments);
  editingTableRenderInProgress = true;
  try {
    tbody.innerHTML = '';
    activeSegmentIndex = -1;
    activeSegmentIndexesKey = null;
    activeSegmentIndexes = new Set();
    selectedSegmentIndex = -1;
    selectedSegmentIndexes = new Set();
    selectionAnchorIndex = -1;
    suppressSegmentRowClick = false;
    for (const [index, segment] of segments.entries()) {
      const tr = document.createElement('tr');
      tr.dataset.id = segment.id;
      tr.dataset.index = String(index);
      tr.tabIndex = -1;
      tr.innerHTML = `
        <td class="time-cell">
          <input class="start" type="number" min="0" step="0.01" value="${escapeHtml(formatEditableTime(segment.start))}" aria-label="${escapeHtml(t('segments.start'))} ${index + 1}">
          <span class="timecode" aria-hidden="true"></span>
        </td>
        <td class="time-cell">
          <input class="end" type="number" min="0" step="0.01" value="${escapeHtml(formatEditableTime(segment.end))}" aria-label="${escapeHtml(t('segments.end'))} ${index + 1}">
          <span class="timecode" aria-hidden="true"></span>
        </td>
        <td><input class="speaker" type="text" value="${escapeHtml(segment.speaker)}" aria-label="${escapeHtml(t('segments.speaker'))} ${index + 1}"></td>
        <td class="subtitle-cell">
          <textarea class="text" rows="1" aria-label="${escapeHtml(t('segments.subtitle'))} ${index + 1}">${escapeHtml(segment.text)}</textarea>
          <div class="row-error" id="segmentError${index}"></div>
        </td>
      `;
      tr.addEventListener('click', (event) => {
        if (suppressSegmentRowClick) {
          suppressSegmentRowClick = false;
          return;
        }
        const rowIndex = Number(tr.dataset.index);
        const toggle = event.ctrlKey || event.metaKey;
        if (!event.altKey && (toggle || event.shiftKey)) {
          event.preventDefault();
          tr.focus({ preventScroll: true });
          if (event.shiftKey) selectSegmentRangeTo(rowIndex, toggle);
          else toggleSelectedSegment(rowIndex);
          return;
        }
        if (event.target.closest('input, textarea')) return;
        tr.focus({ preventScroll: true });
        setSelectedSegment(rowIndex);
        const start = Number(tr.querySelector('.start').value);
        if (Number.isFinite(start)) preview.currentTime = Math.max(0, start);
        const latestSegments = collectSegments();
        const activeIndexes = activeSegmentIndexesAt(Number(preview.currentTime || 0), latestSegments);
        setActiveSegment(rowIndex, false, activeIndexes.includes(rowIndex) ? activeIndexes : [rowIndex]);
        updateSubtitlePreview(latestSegments, activeIndexes.includes(rowIndex) ? activeIndexes : [rowIndex]);
      });
      tbody.appendChild(tr);
      resizeSegmentRow(tr, false);
    }
    renderSpeakerMap(segments, options);
    validateEditorSegments();
    syncActiveSegment();
    updateEditorHistoryControls();
  } finally {
    editingTableRenderInProgress = false;
  }
}

function resizeSegmentTextarea(textarea, expanded) {
  if (!textarea) return;
  const maxHeight = expanded ? 112 : 48;
  textarea.style.height = 'auto';
  const naturalHeight = textarea.scrollHeight;
  const nextHeight = Math.max(30, Math.min(naturalHeight, maxHeight));
  textarea.style.height = nextHeight + 'px';
  textarea.style.overflowY = naturalHeight > maxHeight ? 'auto' : 'hidden';
}

function resizeSegmentRow(tr, expanded) {
  resizeSegmentTextarea(tr && tr.querySelector('textarea.text'), expanded);
}

function collectSegments() {
  return [...tbody.querySelectorAll('tr')].map((tr, index) => ({
    id: tr.dataset.id || `seg_${String(index + 1).padStart(4, '0')}`,
    start: parseSegmentTimeInput(tr.querySelector('.start')),
    end: parseSegmentTimeInput(tr.querySelector('.end')),
    speaker: tr.querySelector('.speaker').value,
    text: tr.querySelector('.text').value
  }));
}

function formatEditableTime(value) {
  const number = Number(value);
  return Number.isFinite(number) ? String(number) : '';
}

function formatTimecode(value) {
  if (!Number.isFinite(value) || value < 0) return '--:--.---';
  const totalMilliseconds = Math.round(value * 1000);
  const milliseconds = totalMilliseconds % 1000;
  const totalSeconds = Math.floor(totalMilliseconds / 1000);
  const seconds = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const minutes = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60);
  const millisecondText = String(milliseconds).padStart(3, '0');
  if (hours > 0) {
    return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}.${millisecondText}`;
  }
  return `${String(totalMinutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}.${millisecondText}`;
}

const waveformTickSteps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400];

function currentWaveformData() {
  return waveformData && currentJob && waveformJobId === currentJob.id ? waveformData : null;
}

function refreshWaveformSegments(segments) {
  const source = segments || collectSegments();
  waveformSegments = source.map((segment) => ({
    start: Number(segment.start),
    end: Number(segment.end),
  }));
}

function mediaDurationSeconds() {
  const data = currentWaveformData();
  const waveformDuration = data ? Number(data.duration) : 0;
  if (Number.isFinite(waveformDuration) && waveformDuration > 0) return waveformDuration;
  const mediaDuration = Number(preview.duration);
  return Number.isFinite(mediaDuration) && mediaDuration > 0 ? mediaDuration : 0;
}

function formatClock(value) {
  if (!Number.isFinite(value) || value < 0) return '0:00';
  const totalSeconds = Math.floor(value);
  const seconds = totalSeconds % 60;
  const minutes = Math.floor(totalSeconds / 60) % 60;
  const hours = Math.floor(totalSeconds / 3600);
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
  }
  return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

function waveformTickStep(duration) {
  return waveformTickSteps.find((step) => duration / step <= 6) || waveformTickSteps[waveformTickSteps.length - 1];
}

function waveformView() {
  const duration = mediaDurationSeconds();
  const zoom = Math.max(1, waveformZoom);
  if (!(duration > 0)) {
    return { duration: 0, zoom: 1, viewDuration: 0, start: 0, end: 0 };
  }
  const viewDuration = duration / zoom;
  const maxStart = Math.max(0, duration - viewDuration);
  const start = Math.max(0, Math.min(maxStart, waveformViewStart));
  return { duration, zoom, viewDuration, start, end: start + viewDuration };
}

function waveformTimeToX(time, width, view = waveformView()) {
  if (!(view.viewDuration > 0)) return 0;
  return ((time - view.start) / view.viewDuration) * width;
}

function waveformXToTime(x, width, view = waveformView()) {
  if (!(view.viewDuration > 0)) return view.start;
  return view.start + (x / width) * view.viewDuration;
}

function updateWaveformZoomLabel() {
  if (!waveformZoomEl) return;
  waveformZoomEl.textContent = waveformZoom > 1.001
    ? `×${waveformZoom >= 10 ? waveformZoom.toFixed(0) : waveformZoom.toFixed(1)}`
    : '';
}

function resetWaveformZoom() {
  if (waveformZoom === 1 && waveformViewStart === 0) return;
  waveformZoom = 1;
  waveformViewStart = 0;
  stopWaveformFollow();
  waveformHoverRatio = null;
  waveformTooltipEl.classList.add('is-hidden');
  waveformBaseDirty = true;
  updateWaveformZoomLabel();
  ensureWaveformFollow();
  drawWaveform();
}

function updateWaveformFollow(time) {
  const view = waveformView();
  if (waveformZoom <= 1) {
    if (waveformViewStart !== 0) {
      waveformViewStart = 0;
      waveformBaseDirty = true;
    }
    return;
  }
  if (!(view.viewDuration > 0) || !followPlaybackToggle.checked) return;
  const current = Number.isFinite(time) ? time : Number(preview.currentTime || 0);
  const playing = !preview.paused && !preview.ended;
  if (playing) return;
  if (current < view.start || current > view.end) {
    waveformViewStart = Math.max(
      0,
      Math.min(view.duration - view.viewDuration, current - view.viewDuration * 0.5),
    );
    waveformBaseDirty = true;
  }
}

function startWaveformFollow() {
  if (waveformFollowRaf) return;
  waveformFollowLastTime = performance.now();
  waveformFollowRaf = requestAnimationFrame(stepWaveformFollow);
}

function stopWaveformFollow() {
  if (!waveformFollowRaf) return;
  cancelAnimationFrame(waveformFollowRaf);
  waveformFollowRaf = 0;
}

function stepWaveformFollow(now) {
  waveformFollowRaf = 0;
  if (
    !currentJob
    || workbench.classList.contains('is-hidden')
    || preview.paused
    || preview.ended
    || waveformZoom <= 1
    || !followPlaybackToggle.checked
  ) {
    return;
  }
  const view = waveformView();
  if (!(view.viewDuration > 0)) return;
  const current = Number(preview.currentTime || 0);
  const target = Math.max(
    0,
    Math.min(view.duration - view.viewDuration, current - view.viewDuration * 0.35),
  );
  const elapsed = Math.max(0.001, Math.min(0.1, (now - waveformFollowLastTime) / 1000 || 1 / 60));
  waveformFollowLastTime = now;
  const remaining = target - waveformViewStart;
  if (Math.abs(remaining) > 0.001) {
    waveformViewStart += remaining * (1 - Math.exp(-elapsed / 0.12));
  } else {
    waveformViewStart = target;
  }
  waveformBaseDirty = true;
  drawWaveform();
  waveformFollowRaf = requestAnimationFrame(stepWaveformFollow);
}

function ensureWaveformFollow() {
  const view = waveformView();
  const shouldFollow = Boolean(
    currentJob
    && !workbench.classList.contains('is-hidden')
    && waveformZoom > 1
    && followPlaybackToggle.checked
    && view.viewDuration > 0
    && !preview.paused
    && !preview.ended
  );
  if (shouldFollow) startWaveformFollow();
  else stopWaveformFollow();
}

function setWaveformStatusKey(key) {
  waveformStatusKey = key || '';
  waveformStatusEl.textContent = waveformStatusKey ? t(waveformStatusKey) : '';
  waveformBaseDirty = true;
}

async function loadWaveform(job) {
  if (!job || !job.id) return;
  const jobId = job.id;
  if (waveformJobId === jobId && waveformData) return;
  if (waveformJobId !== jobId) {
    stopWaveformFollow();
    waveformZoom = 1;
    waveformViewStart = 0;
    updateWaveformZoomLabel();
  }
  const sequence = ++waveformRequestSequence;
  waveformJobId = jobId;
  waveformHoverRatio = null;
  waveformTooltipEl.classList.add('is-hidden');
  const cached = waveformCache.get(jobId);
  if (cached) {
    waveformData = cached;
    setWaveformStatusKey('');
    drawWaveform();
    return;
  }
  waveformData = null;
  setWaveformStatusKey('waveform.loading');
  drawWaveform();
  try {
    const res = await fetch(apiUrl(`api/jobs/${jobId}/waveform`), { cache: 'no-store' });
    let data = null;
    try {
      data = await res.json();
    } catch (err) {}
    if (!res.ok || !data || !Array.isArray(data.peaks) || !data.peaks.length) {
      throw new Error('waveform unavailable');
    }
    if (sequence !== waveformRequestSequence) return;
    waveformCache.set(jobId, data);
    if (!currentJob || currentJob.id !== jobId) return;
    waveformData = data;
    setWaveformStatusKey('');
    drawWaveform();
  } catch (err) {
    if (sequence !== waveformRequestSequence) return;
    if (!currentJob || currentJob.id !== jobId) return;
    waveformData = null;
    setWaveformStatusKey('waveform.unavailable');
    drawWaveform();
  }
}

function drawWaveformBase(canvas, width, height, dpr) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#fffdfa';
  ctx.fillRect(0, 0, width, height);
  const data = currentWaveformData();
  const duration = mediaDurationSeconds();
  const view = waveformView();
  const top = 14;
  const bottom = Math.max(top + 12, height - 16);
  const mid = (top + bottom) / 2;
  const half = Math.max(4, (bottom - top) / 2);
  if (duration > 0 && view.viewDuration > 0) {
    const step = waveformTickStep(view.viewDuration);
    ctx.strokeStyle = 'rgba(216, 211, 199, 0.7)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#8a857d';
    ctx.font = '10px Inter, system-ui, sans-serif';
    ctx.textBaseline = 'top';
    const firstTick = Math.ceil(view.start / step) * step;
    for (let tick = firstTick; tick <= view.end + step * 0.25; tick += step) {
      const x = Math.max(0, Math.min(width, waveformTimeToX(tick, width, view)));
      ctx.beginPath();
      ctx.moveTo(x, 11);
      ctx.lineTo(x, height - 2);
      ctx.stroke();
      ctx.textAlign = x < 20 ? 'left' : x > width - 20 ? 'right' : 'center';
      ctx.fillText(formatClock(tick), Math.max(2, Math.min(width - 2, x)), 0);
    }
  }
  if (data && Array.isArray(data.peaks) && data.peaks.length && duration > 0 && view.viewDuration > 0) {
    const peaks = data.peaks;
    ctx.fillStyle = 'rgba(0, 125, 119, 0.38)';
    for (let x = 0; x < width; x += 1) {
      const startTime = waveformXToTime(x, width, view);
      const endTime = waveformXToTime(x + 1, width, view);
      const first = Math.min(peaks.length - 1, Math.max(0, Math.floor((startTime / duration) * peaks.length)));
      const last = Math.min(
        peaks.length,
        Math.max(first + 1, Math.ceil((endTime / duration) * peaks.length)),
      );
      let amplitude = 0;
      for (let index = first; index < last; index += 1) {
        const value = Number(peaks[index]) || 0;
        if (value > amplitude) amplitude = value;
      }
      if (amplitude <= 0.005) continue;
      const bar = Math.max(1, amplitude * half);
      ctx.fillRect(x, mid - bar, 1, bar * 2);
    }
    const segments = waveformSegments;
    const laneY = height - 13;
    const laneHeight = 8;
    for (const [index, segment] of segments.entries()) {
      const start = Number(segment.start);
      const end = Number(segment.end);
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
      const x0 = Math.max(0, Math.min(width, waveformTimeToX(start, width, view)));
      const x1 = Math.max(0, Math.min(width, waveformTimeToX(end, width, view)));
      if (x1 <= 0 || x0 >= width) continue;
      ctx.fillStyle = index % 2
        ? 'rgba(0, 125, 119, 0.28)'
        : 'rgba(189, 138, 22, 0.32)';
      ctx.fillRect(Math.floor(x0), laneY, Math.max(1, Math.ceil(x1 - x0)), laneHeight);
    }
  } else if (waveformStatusKey) {
    ctx.fillStyle = '#8a857d';
    ctx.font = '11px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(t(waveformStatusKey), width / 2, height / 2);
  }
}

function drawWaveform() {
  if (!waveformWrapEl || !waveformCanvasEl) return;
  const width = waveformWrapEl.clientWidth;
  const height = waveformWrapEl.clientHeight;
  if (width <= 0 || height <= 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(width * dpr);
  const pixelHeight = Math.round(height * dpr);
  if (waveformCanvasEl.width !== pixelWidth || waveformCanvasEl.height !== pixelHeight) {
    waveformCanvasEl.width = pixelWidth;
    waveformCanvasEl.height = pixelHeight;
    waveformBaseDirty = true;
  }
  if (
    waveformBaseDirty
    || !waveformBaseCanvas
    || waveformBaseCanvas.width !== pixelWidth
    || waveformBaseCanvas.height !== pixelHeight
  ) {
    if (!waveformBaseCanvas) waveformBaseCanvas = document.createElement('canvas');
    waveformBaseCanvas.width = pixelWidth;
    waveformBaseCanvas.height = pixelHeight;
    drawWaveformBase(waveformBaseCanvas, width, height, dpr);
    waveformBaseDirty = false;
  }
  const ctx = waveformCanvasEl.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, pixelWidth, pixelHeight);
  ctx.drawImage(waveformBaseCanvas, 0, 0);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const duration = mediaDurationSeconds();
  const view = waveformView();
  if (duration > 0 && view.viewDuration > 0) {
    if (selectedSegmentIndexes.size) {
      const laneY = height - 13;
      const laneHeight = 8;
      ctx.fillStyle = '#bd8a16';
      for (const index of selectedSegmentIndexes) {
        const segment = waveformSegments[index];
        if (!segment) continue;
        const start = Number(segment.start);
        const end = Number(segment.end);
        if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
        const x0 = Math.max(0, Math.min(width, waveformTimeToX(start, width, view)));
        const x1 = Math.max(0, Math.min(width, waveformTimeToX(end, width, view)));
        if (x1 <= 0 || x0 >= width) continue;
        ctx.fillRect(Math.floor(x0), laneY, Math.max(1, Math.ceil(x1 - x0)), laneHeight);
      }
    }
    if (activeSegmentIndexes.size) {
      const laneY = height - 13;
      const laneHeight = 8;
      ctx.fillStyle = '#007d77';
      for (const index of activeSegmentIndexes) {
        const segment = waveformSegments[index];
        if (!segment) continue;
        const start = Number(segment.start);
        const end = Number(segment.end);
        if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
        const x0 = Math.max(0, Math.min(width, waveformTimeToX(start, width, view)));
        const x1 = Math.max(0, Math.min(width, waveformTimeToX(end, width, view)));
        if (x1 <= 0 || x0 >= width) continue;
        ctx.fillRect(Math.floor(x0), laneY, Math.max(1, Math.ceil(x1 - x0)), laneHeight);
      }
    }
    if (waveformDragSelection) {
      const startTime = Math.max(0, Math.min(duration, Math.min(
        waveformDragSelection.startTime,
        waveformDragSelection.endTime,
      )));
      const endTime = Math.max(0, Math.min(duration, Math.max(
        waveformDragSelection.startTime,
        waveformDragSelection.endTime,
      )));
      const x0 = Math.max(0, Math.min(width, waveformTimeToX(startTime, width, view)));
      const x1 = Math.max(0, Math.min(width, waveformTimeToX(endTime, width, view)));
      if (x1 > x0) {
        ctx.fillStyle = 'rgba(0, 125, 119, 0.16)';
        ctx.fillRect(x0, 10, x1 - x0, height - 12);
        ctx.strokeStyle = '#007d77';
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 0.5, 10.5, Math.max(0, x1 - x0 - 1), Math.max(0, height - 13));
      }
    }
    const currentTime = Math.max(0, Math.min(duration, Number(preview.currentTime || 0)));
    if (currentTime >= view.start && currentTime <= view.end) {
      const x = waveformTimeToX(currentTime, width, view);
      ctx.strokeStyle = '#c94b35';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x, 10);
      ctx.lineTo(x, height - 2);
      ctx.stroke();
    }
  }
  if (waveformHoverRatio != null) {
    const x = waveformHoverRatio * width;
    ctx.strokeStyle = 'rgba(29, 31, 34, 0.45)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, 10);
    ctx.lineTo(x, height - 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function waveformTimeAtEvent(event) {
  const rect = waveformWrapEl.getBoundingClientRect();
  if (rect.width <= 0) return null;
  const duration = mediaDurationSeconds();
  if (duration <= 0) return null;
  const x = Math.max(0, Math.min(rect.width, event.clientX - rect.left));
  const ratio = x / rect.width;
  return { ratio, time: waveformXToTime(x, rect.width), rect };
}

function handleWaveformHover(event) {
  const info = waveformTimeAtEvent(event);
  if (!info) return;
  waveformHoverRatio = info.ratio;
  const active = collectSegments().find((segment) => segmentContainsTime(segment, info.time));
  let text = formatTimecode(info.time);
  if (active) {
    const speaker = active.speaker ? `${speakerDisplayName(active.speaker)}: ` : '';
    const sentence = String(active.text || '').replace(/\s+/g, ' ').trim();
    if (sentence) {
      text += ` · ${speaker}${sentence.length > 90 ? sentence.slice(0, 90) + '…' : sentence}`;
    }
  }
  waveformTooltipEl.textContent = text;
  waveformTooltipEl.classList.remove('is-hidden');
  drawWaveform();
}

function handleWaveformLeave() {
  waveformHoverRatio = null;
  waveformTooltipEl.classList.add('is-hidden');
  drawWaveform();
}

function handleWaveformMouseDown(event) {
  if (event.button !== 0) return;
  const info = waveformTimeAtEvent(event);
  if (!info) return;
  cancelWaveformDrag();
  suppressWaveformClick = false;
  const additive = !!(event.ctrlKey || event.metaKey);
  waveformDragState = {
    startX: event.clientX,
    startY: event.clientY,
    startTime: info.time,
    endTime: info.time,
    additive,
    base: new Set(additive ? selectedSegmentIndexes : []),
    basePrimary: selectedSegmentIndex,
    active: false,
  };
  window.addEventListener('mousemove', handleWaveformDragMove);
  window.addEventListener('mouseup', handleWaveformDragEnd);
  window.addEventListener('blur', cancelWaveformDrag);
}

function updateWaveformDragSelection(state) {
  const indexes = selectedSegmentIndexesInTimeRange(state.startTime, state.endTime, waveformSegments);
  if (!indexes.length && state.additive) return;
  const next = new Set(state.base);
  for (const index of indexes) next.add(index);
  const primary = state.additive && next.has(state.basePrimary)
    ? state.basePrimary
    : (indexes.length ? indexes[indexes.length - 1] : -1);
  setSelectedSegments(next, primary, primary);
}

function handleWaveformDragMove(event) {
  const state = waveformDragState;
  if (!state) return;
  const info = waveformTimeAtEvent(event);
  if (!info) return;
  state.endTime = info.time;
  if (!state.active) {
    if (Math.hypot(event.clientX - state.startX, event.clientY - state.startY) < 5) return;
    state.active = true;
  }
  event.preventDefault();
  waveformDragSelection = { startTime: state.startTime, endTime: state.endTime };
  updateWaveformDragSelection(state);
  drawWaveform();
}

function handleWaveformDragEnd(event) {
  const state = waveformDragState;
  if (!state) return;
  if (state.active) {
    const info = waveformTimeAtEvent(event);
    if (info) {
      state.endTime = info.time;
      waveformDragSelection = { startTime: state.startTime, endTime: state.endTime };
      updateWaveformDragSelection(state);
    }
    suppressWaveformClick = true;
  }
  cancelWaveformDrag();
}

function cancelWaveformDrag() {
  if (!waveformDragState) return;
  window.removeEventListener('mousemove', handleWaveformDragMove);
  window.removeEventListener('mouseup', handleWaveformDragEnd);
  window.removeEventListener('blur', cancelWaveformDrag);
  waveformDragState = null;
  waveformDragSelection = null;
  drawWaveform();
}

function handleWaveformClick(event) {
  if (suppressWaveformClick) {
    suppressWaveformClick = false;
    return;
  }
  const info = waveformTimeAtEvent(event);
  if (!info) return;
  waveformCanvasEl.focus({ preventScroll: true });
  try {
    preview.currentTime = info.time;
  } catch (err) {}
  syncActiveSegment(info.time, true);
  drawWaveform();
}

function handleWaveformWheel(event) {
  const duration = mediaDurationSeconds();
  const rect = waveformWrapEl.getBoundingClientRect();
  if (!(duration > 0) || rect.width <= 0) return;
  event.preventDefault();
  const x = Math.max(0, Math.min(rect.width, event.clientX - rect.left));
  const ratio = x / rect.width;
  const view = waveformView();
  const anchorTime = view.start + ratio * view.viewDuration;
  const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1);
  const nextZoom = Math.max(1, Math.min(128, waveformZoom * Math.exp(-delta * 0.0022)));
  if (Math.abs(nextZoom - waveformZoom) < 0.0001) return;
  waveformZoom = nextZoom;
  const nextViewDuration = duration / waveformZoom;
  waveformViewStart = Math.max(
    0,
    Math.min(duration - nextViewDuration, anchorTime - ratio * nextViewDuration),
  );
  waveformHoverRatio = null;
  waveformTooltipEl.classList.add('is-hidden');
  waveformBaseDirty = true;
  updateWaveformZoomLabel();
  ensureWaveformFollow();
  drawWaveform();
}

function togglePreviewPlayback() {
  if (!currentJob) return;
  if (preview.paused || preview.ended) {
    if (preview.ended) {
      try {
        preview.currentTime = 0;
      } catch (err) {}
    }
    const promise = preview.play();
    if (promise && typeof promise.catch === 'function') {
      promise.catch(() => updatePlaybackControls());
    }
  } else {
    preview.pause();
  }
}

function togglePreviewMute() {
  preview.muted = !preview.muted;
  updatePlaybackControls();
}

function togglePreviewFullscreen() {
  if (document.fullscreenElement) {
    if (typeof document.exitFullscreen === 'function') {
      const promise = document.exitFullscreen();
      if (promise && typeof promise.catch === 'function') promise.catch(() => {});
    }
    return;
  }
  if (!previewFrameEl || typeof previewFrameEl.requestFullscreen !== 'function') return;
  const promise = previewFrameEl.requestFullscreen();
  if (promise && typeof promise.catch === 'function') promise.catch(() => {});
}

function updatePlaybackClock() {
  if (!previewTimeEl) return;
  const current = Number.isFinite(Number(preview.currentTime)) ? Number(preview.currentTime) : 0;
  const mediaDuration = Number(preview.duration);
  const duration = Number.isFinite(mediaDuration) && mediaDuration > 0
    ? mediaDuration
    : mediaDurationSeconds();
  const text = `${formatClock(current)} / ${formatClock(duration)}`;
  if (text === lastPlaybackClockText) return;
  lastPlaybackClockText = text;
  previewTimeEl.textContent = text;
}

function updatePlaybackControls() {
  if (!togglePlaybackBtn) return;
  const playing = !preview.paused && !preview.ended;
  const playKey = playing ? 'preview.pause' : 'preview.play';
  togglePlaybackBtn.classList.toggle('is-playing', playing);
  togglePlaybackBtn.setAttribute('aria-label', t(playKey));
  togglePlaybackBtn.title = t(playKey);
  const muteKey = preview.muted ? 'preview.unmute' : 'preview.mute';
  toggleMuteBtn.classList.toggle('is-muted', preview.muted);
  toggleMuteBtn.setAttribute('aria-label', t(muteKey));
  toggleMuteBtn.title = t(muteKey);
  const fullscreenKey = previewFullscreen ? 'preview.exitFullscreen' : 'preview.fullscreen';
  toggleFullscreenBtn.setAttribute('aria-label', t(fullscreenKey));
  toggleFullscreenBtn.title = t(fullscreenKey);
  if (volumeRangeEl) {
    const volume = Math.max(0, Math.min(1, Number(preview.volume)));
    volumeRangeEl.value = String(volume);
    volumeRangeEl.setAttribute('aria-valuetext', `${Math.round(volume * 100)}%`);
  }
  if (playbackRateSelect && Number.isFinite(Number(preview.playbackRate))) {
    const value = String(preview.playbackRate);
    if ([...playbackRateSelect.options].some((option) => option.value === value)) {
      playbackRateSelect.value = value;
    }
  }
  updatePlaybackClock();
}

function validateSegmentRow(tr, index) {
  const startInput = tr.querySelector('.start');
  const endInput = tr.querySelector('.end');
  const speakerInput = tr.querySelector('.speaker');
  const textInput = tr.querySelector('.text');
  const rowError = tr.querySelector('.row-error');
  const start = parseSegmentTimeInput(startInput);
  const end = parseSegmentTimeInput(endInput);
  const startIsNumber = Number.isFinite(start);
  const endIsNumber = Number.isFinite(end);
  const issues = [];
  let startInvalid = !startIsNumber || start < 0;
  let endInvalid = !endIsNumber || end < 0;
  if (!startIsNumber) issues.push('validation.startRequired');
  else if (start < 0) issues.push('validation.startNonNegative');
  if (!endIsNumber) issues.push('validation.endRequired');
  else if (end < 0) issues.push('validation.endNonNegative');
  if (startIsNumber && endIsNumber && start >= 0 && end >= 0 && end <= start) {
    issues.push('validation.endAfterStart');
    startInvalid = true;
    endInvalid = true;
  }
  const invalid = issues.length > 0;
  startInput.setAttribute('aria-label', `${t('segments.start')} ${index + 1}`);
  endInput.setAttribute('aria-label', `${t('segments.end')} ${index + 1}`);
  speakerInput.setAttribute('aria-label', `${t('segments.speaker')} ${index + 1}`);
  textInput.setAttribute('aria-label', `${t('segments.subtitle')} ${index + 1}`);
  tr.classList.toggle('invalid', invalid);
  for (const input of [startInput, endInput]) {
    if (!invalid) input.removeAttribute('aria-invalid');
  }
  if (startInvalid) startInput.setAttribute('aria-invalid', 'true');
  if (endInvalid) endInput.setAttribute('aria-invalid', 'true');
  if (invalid) {
    startInput.setAttribute('aria-describedby', `segmentError${index}`);
    endInput.setAttribute('aria-describedby', `segmentError${index}`);
  } else {
    startInput.removeAttribute('aria-describedby');
    endInput.removeAttribute('aria-describedby');
  }
  startInput.closest('td').querySelector('.timecode').textContent = formatTimecode(start);
  endInput.closest('td').querySelector('.timecode').textContent = formatTimecode(end);
  rowError.textContent = issues.map((key) => t(key)).join(' · ');
  return invalid;
}

function validateEditorSegments(options = {}) {
  let invalidCount = 0;
  let firstInvalidRow = -1;
  for (const [index, tr] of [...tbody.querySelectorAll('tr')].entries()) {
    if (validateSegmentRow(tr, index)) {
      invalidCount += 1;
      if (firstInvalidRow < 0) firstInvalidRow = index;
    }
  }
  editorValidationEl.hidden = invalidCount === 0;
  editorValidationEl.textContent = invalidCount
    ? t('validation.invalidRowCount', { count: invalidCount })
    : '';
  if (invalidCount === 0 && taskNoticeDescriptor && taskNoticeDescriptor.messageKey === 'validation.saveBlocked') {
    setTaskNotice('', '');
  }
  if (options.focusFirst && firstInvalidRow >= 0) {
    const tr = tbody.querySelectorAll('tr')[firstInvalidRow];
    setSelectedSegment(firstInvalidRow);
    scrollSegmentRowIntoView(tr);
    const focusTarget = tr.querySelector('[aria-invalid="true"]') || tr.querySelector('.start');
    if (focusTarget) focusTarget.focus({ preventScroll: true });
  }
  return invalidCount === 0;
}

function renderEditorStatus() {
  let message = '';
  if (editorStatusDescriptor) {
    message = editorStatusDescriptor.plural
      ? tp(editorStatusDescriptor.key, editorStatusDescriptor.count, editorStatusDescriptor.params)
      : t(editorStatusDescriptor.key, editorStatusDescriptor.params);
  }
  editorStatusEl.textContent = message;
  editorStatusEl.classList.toggle('error', editorStatusDescriptor && editorStatusDescriptor.kind === 'error');
}

function setEditorStatus(key, params = {}, options = {}) {
  editorStatusDescriptor = key ? {
    key,
    params,
    plural: !!options.plural,
    count: options.count,
    kind: options.kind || '',
  } : null;
  renderEditorStatus();
}

function updateFindToggleLabel() {
  if (!toggleFindRowBtn || !editorFindRowEl) return;
  toggleFindRowBtn.textContent = t(editorFindRowEl.hidden ? 'editor.findToggle' : 'editor.findHide');
}

function setEditorFindVisible(visible) {
  if (!editorFindRowEl) return;
  editorFindRowEl.hidden = !visible;
  updateFindToggleLabel();
  if (visible) {
    subtitleFindInput.focus();
    subtitleFindInput.select();
  }
}

function closeToolbarMore() {
  const details = startAtPlaybackBtn && startAtPlaybackBtn.closest('details');
  if (details) details.open = false;
}

function currentSelectedSegmentIndex() {
  const rowCount = tbody.querySelectorAll('tr').length;
  return selectedSegmentIndex >= 0 && selectedSegmentIndex < rowCount ? selectedSegmentIndex : -1;
}

function currentSelectedSegmentIndexes() {
  const indexes = [...selectedSegmentIndexes]
    .filter((index) => Number.isInteger(index) && index >= 0 && index < tbody.querySelectorAll('tr').length)
    .sort((left, right) => left - right);
  if (indexes.length) return indexes;
  const primary = currentSelectedSegmentIndex();
  return primary >= 0 ? [primary] : [];
}

function setSelectedSegments(indexes, primaryIndex = -1, anchorIndex = primaryIndex) {
  const rowCount = tbody.querySelectorAll('tr').length;
  const valid = new Set();
  for (const index of indexes || []) {
    const normalized = Number(index);
    if (Number.isInteger(normalized) && normalized >= 0 && normalized < rowCount) valid.add(normalized);
  }
  selectedSegmentIndexes = valid;
  const normalizedPrimary = Number(primaryIndex);
  selectedSegmentIndex = valid.has(normalizedPrimary) ? normalizedPrimary : (valid.size ? Math.min(...valid) : -1);
  const normalizedAnchor = Number(anchorIndex);
  selectionAnchorIndex = valid.has(normalizedAnchor) ? normalizedAnchor : selectedSegmentIndex;
  for (const [index, tr] of [...tbody.querySelectorAll('tr')].entries()) {
    tr.classList.toggle('selected', selectedSegmentIndexes.has(index));
  }
  updateSegmentActionControls();
  if (!waveformFollowRaf) drawWaveform();
}

function setSelectedSegment(index) {
  const normalized = Number(index);
  if (!Number.isInteger(normalized) || normalized < 0) {
    setSelectedSegments([], -1, -1);
    return;
  }
  setSelectedSegments([normalized], normalized, normalized);
}

function toggleSelectedSegment(index) {
  const rowCount = tbody.querySelectorAll('tr').length;
  if (!Number.isInteger(index) || index < 0 || index >= rowCount) return;
  const next = new Set(selectedSegmentIndexes);
  let primary = selectedSegmentIndex;
  let anchor = selectionAnchorIndex;
  if (next.has(index)) {
    next.delete(index);
    if (primary === index) primary = next.size ? Math.min(...next) : -1;
    if (!next.has(anchor)) anchor = primary;
  } else {
    next.add(index);
    primary = index;
    anchor = index;
  }
  setSelectedSegments(next, primary, anchor);
}

function selectSegmentRangeTo(index, additive = false) {
  const rowCount = tbody.querySelectorAll('tr').length;
  if (!Number.isInteger(index) || index < 0 || index >= rowCount) return;
  const anchor = Number.isInteger(selectionAnchorIndex) && selectionAnchorIndex >= 0 && selectionAnchorIndex < rowCount
    ? selectionAnchorIndex
    : index;
  const start = Math.min(anchor, index);
  const end = Math.max(anchor, index);
  const next = additive ? new Set(selectedSegmentIndexes) : new Set();
  for (let rowIndex = start; rowIndex <= end; rowIndex += 1) next.add(rowIndex);
  setSelectedSegments(next, index, anchor);
}

function selectedSegmentIndexesInTimeRange(startTime, endTime, segments) {
  const start = Math.min(startTime, endTime);
  const end = Math.max(startTime, endTime);
  const indexes = [];
  for (const [index, segment] of (segments || []).entries()) {
    const segmentStart = Number(segment.start);
    const segmentEnd = Number(segment.end);
    if (
      Number.isFinite(segmentStart)
      && Number.isFinite(segmentEnd)
      && segmentEnd > segmentStart
      && segmentEnd > start
      && segmentStart < end
    ) {
      indexes.push(index);
    }
  }
  return indexes;
}

function selectedSegmentIndexesInRectangle(left, top, right, bottom) {
  const indexes = [];
  const rows = tbody.querySelectorAll('tr');
  for (const [index, tr] of [...rows].entries()) {
    const rect = tr.getBoundingClientRect();
    if (rect.width <= 0 && rect.height <= 0) continue;
    if (rect.right < left || rect.left > right || rect.bottom < top || rect.top > bottom) continue;
    indexes.push(index);
  }
  return indexes;
}

function handleSegmentRowMouseDown(event) {
  if (event.button !== 0) return;
  const target = event.target instanceof Element ? event.target : null;
  const tr = target ? target.closest('#segments tr') : null;
  if (!tr || !tbody.contains(tr)) return;
  suppressSegmentRowClick = false;
  if (event.altKey || (!event.ctrlKey && !event.metaKey && !event.shiftKey)) return;
  event.preventDefault();
  event.stopPropagation();
  if (event.shiftKey) beginSegmentBoxSelection(event, tr);
}

function beginSegmentBoxSelection(event, tr) {
  cancelSegmentBoxSelection();
  const additive = !!(event.ctrlKey || event.metaKey);
  segmentBoxSelection = {
    startX: event.clientX,
    startY: event.clientY,
    pointerX: event.clientX,
    pointerY: event.clientY,
    startRow: Number(tr.dataset.index),
    additive,
    base: new Set(additive ? selectedSegmentIndexes : []),
    basePrimary: selectedSegmentIndex,
    active: false,
    box: null,
  };
  window.addEventListener('mousemove', handleSegmentBoxMouseMove);
  window.addEventListener('mouseup', handleSegmentBoxMouseUp);
  window.addEventListener('blur', cancelSegmentBoxSelection);
}

function segmentBoxBounds(state) {
  return {
    left: Math.min(state.startX, state.pointerX),
    top: Math.min(state.startY, state.pointerY),
    right: Math.max(state.startX, state.pointerX),
    bottom: Math.max(state.startY, state.pointerY),
  };
}

function updateSegmentBoxSelection(state) {
  const bounds = segmentBoxBounds(state);
  const indexes = selectedSegmentIndexesInRectangle(bounds.left, bounds.top, bounds.right, bounds.bottom);
  if (!indexes.length && state.additive) return;
  const next = new Set(state.base);
  for (const index of indexes) next.add(index);
  const primary = state.additive && next.has(state.basePrimary)
    ? state.basePrimary
    : (indexes.length ? indexes[indexes.length - 1] : -1);
  setSelectedSegments(next, primary, indexes.length ? state.startRow : primary);
}

function handleSegmentBoxMouseMove(event) {
  const state = segmentBoxSelection;
  if (!state) return;
  state.pointerX = event.clientX;
  state.pointerY = event.clientY;
  if (!state.active) {
    if (Math.hypot(state.pointerX - state.startX, state.pointerY - state.startY) < 5) return;
    state.active = true;
    suppressSegmentRowClick = true;
    state.box = document.createElement('div');
    state.box.className = 'segment-selection-box';
    state.box.setAttribute('aria-hidden', 'true');
    document.body.appendChild(state.box);
    document.body.classList.add('is-box-selecting');
    if (window.getSelection) {
      const selection = window.getSelection();
      if (selection) selection.removeAllRanges();
    }
  }
  event.preventDefault();
  const bounds = segmentBoxBounds(state);
  state.box.style.left = bounds.left + 'px';
  state.box.style.top = bounds.top + 'px';
  state.box.style.width = Math.max(0, bounds.right - bounds.left) + 'px';
  state.box.style.height = Math.max(0, bounds.bottom - bounds.top) + 'px';
  updateSegmentBoxSelection(state);
}

function handleSegmentBoxMouseUp(event) {
  const state = segmentBoxSelection;
  if (!state) return;
  if (state.active) {
    state.pointerX = event.clientX;
    state.pointerY = event.clientY;
    updateSegmentBoxSelection(state);
    suppressSegmentRowClick = true;
  }
  cancelSegmentBoxSelection();
}

function cancelSegmentBoxSelection() {
  const state = segmentBoxSelection;
  if (!state) return;
  window.removeEventListener('mousemove', handleSegmentBoxMouseMove);
  window.removeEventListener('mouseup', handleSegmentBoxMouseUp);
  window.removeEventListener('blur', cancelSegmentBoxSelection);
  if (state.box) state.box.remove();
  document.body.classList.remove('is-box-selecting');
  segmentBoxSelection = null;
}

function clearSearchMatchHighlight() {
  for (const tr of tbody.querySelectorAll('tr')) tr.classList.remove('search-match');
}

function selectSearchMatch(match) {
  const tr = tbody.querySelectorAll('tr')[match.rowIndex];
  if (!tr) return;
  clearSearchMatchHighlight();
  tr.classList.add('search-match');
  setSelectedSegment(match.rowIndex);
  setActiveSegment(match.rowIndex, false, [match.rowIndex]);
  const segments = collectSegments();
  updateSubtitlePreview(segments, [match.rowIndex]);
  scrollSegmentRowIntoView(tr);
  const textarea = tr.querySelector('textarea.text');
  if (!textarea) return;
  textarea.focus({ preventScroll: true });
  const start = Math.max(0, Math.min(textarea.value.length, match.start));
  const end = Math.max(start, Math.min(textarea.value.length, start + match.length));
  textarea.setSelectionRange(start, end);
  resizeSegmentRow(tr, true);
}

function applyEditorSnapshot(snapshot, selectedIndex) {
  speakerNameMap = cloneSpeakerNames(snapshot.speakerNames);
  renderSegments(snapshot.segments, { syncSpeakerNames: false });
  clearSearchMatchHighlight();
  searchCursor = null;
  if (snapshot.segments.length) {
    const nextIndex = selectedIndex >= 0 && selectedIndex < snapshot.segments.length
      ? selectedIndex
      : Math.min(selectedIndex, snapshot.segments.length - 1);
    setSelectedSegment(Math.max(0, nextIndex));
  }
  syncEditorDirtyFromDOM();
}

function undoEditor() {
  if (!currentJob || workbench.classList.contains('is-hidden')) return;
  commitPendingEditorHistory();
  if (editorHistoryIndex <= 0) return;
  const selected = currentSelectedSegmentIndex();
  editorHistoryIndex -= 1;
  applyEditorSnapshot(editorHistory[editorHistoryIndex], selected);
  updateEditorHistoryControls();
}

function redoEditor() {
  if (!currentJob || workbench.classList.contains('is-hidden')) return;
  if (editorHistoryIndex < 0 || editorHistoryIndex >= editorHistory.length - 1) return;
  const selected = currentSelectedSegmentIndex();
  editorHistoryIndex += 1;
  applyEditorSnapshot(editorHistory[editorHistoryIndex], selected);
  updateEditorHistoryControls();
}

function createUniqueSegmentId(segments) {
  const usedIds = new Set(segments.map((segment) => String(segment.id || '')));
  let maximum = 0;
  for (const id of usedIds) {
    const match = id.match(/^seg_(\d+)$/);
    if (match) maximum = Math.max(maximum, Number(match[1]));
  }
  let next = maximum + 1;
  let candidate = `seg_${String(next).padStart(4, '0')}`;
  while (usedIds.has(candidate)) {
    next += 1;
    candidate = `seg_${String(next).padStart(4, '0')}`;
  }
  return candidate;
}

function normalizePlaybackTime(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.max(0, Math.round(number * 1000) / 1000);
}

function finishSegmentMutation(segments, selectedIndex, statusKey, statusParams = {}, options = {}) {
  renderSegments(segments, { syncSpeakerNames: false });
  if (segments.length) {
    const index = Math.max(0, Math.min(segments.length - 1, selectedIndex));
    setSelectedSegment(index);
    if (options.scroll) scrollSegmentRowIntoView(tbody.querySelectorAll('tr')[index]);
    if (options.focusText) {
      const textarea = tbody.querySelectorAll('tr')[index].querySelector('textarea.text');
      textarea.focus({ preventScroll: true });
      textarea.setSelectionRange(textarea.value.length, textarea.value.length);
    }
  }
  recordEditorHistory();
  syncEditorDirtyFromDOM();
  setEditorStatus(statusKey, statusParams, {
    plural: !!options.statusPlural,
    count: options.statusCount,
  });
}

function addSegment() {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const segments = collectSegments();
  const targetIndex = currentSelectedSegmentIndex();
  const insertIndex = targetIndex >= 0 ? targetIndex + 1 : segments.length;
  const base = targetIndex >= 0 ? segments[targetIndex] : null;
  let start = base && Number.isFinite(base.end) && base.end >= 0
    ? normalizePlaybackTime(base.end)
    : normalizePlaybackTime(preview.currentTime);
  const next = segments[insertIndex];
  let end = normalizePlaybackTime(start + 2);
  if (next && Number.isFinite(next.start) && next.start >= 0) {
    if (next.start > start) {
      end = Math.min(end, normalizePlaybackTime(next.start));
      if (end <= start) end = normalizePlaybackTime(start + 0.01);
    } else {
      start = normalizePlaybackTime(next.start);
      end = normalizePlaybackTime(start + 0.01);
    }
  }
  const segment = {
    id: createUniqueSegmentId(segments),
    start,
    end,
    speaker: base ? base.speaker : '',
    text: '',
  };
  segments.splice(insertIndex, 0, segment);
  searchCursor = null;
  clearSearchMatchHighlight();
  finishSegmentMutation(segments, insertIndex, 'editor.rowAdded', {}, { scroll: true, focusText: true });
}

function deleteSelectedSegment() {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const segments = collectSegments();
  const selectedIndexes = currentSelectedSegmentIndexes();
  if (!selectedIndexes.length) {
    setEditorStatus('editor.selectRowFirst', {}, { kind: 'error' });
    return;
  }
  const selectedSet = new Set(selectedIndexes);
  const primaryIndex = selectedSet.has(currentSelectedSegmentIndex())
    ? currentSelectedSegmentIndex()
    : selectedIndexes[0];
  const remaining = segments.filter((_segment, index) => !selectedSet.has(index));
  searchCursor = null;
  clearSearchMatchHighlight();
  finishSegmentMutation(
    remaining,
    Math.min(primaryIndex, remaining.length - 1),
    selectedIndexes.length === 1 ? 'editor.rowDeleted' : 'editor.rowsDeleted',
    { count: selectedIndexes.length },
    {
      statusPlural: selectedIndexes.length > 1,
      statusCount: selectedIndexes.length,
    }
  );
}

function splitSelectedSegmentAtPlayback() {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const segments = collectSegments();
  const targetIndex = currentSelectedSegmentIndex();
  const segment = segments[targetIndex];
  if (!segment) {
    setEditorStatus('editor.selectRowFirst', {}, { kind: 'error' });
    return;
  }
  const splitTime = normalizePlaybackTime(preview.currentTime);
  if (
    !Number.isFinite(segment.start)
    || !Number.isFinite(segment.end)
    || segment.start < 0
    || segment.end <= segment.start
    || splitTime <= segment.start
    || splitTime >= segment.end
  ) {
    setEditorStatus('editor.splitInvalid', {}, { kind: 'error' });
    return;
  }
  const ratio = (splitTime - segment.start) / (segment.end - segment.start);
  const text = String(segment.text || '');
  const cut = Math.max(0, Math.min(text.length, Math.round(text.length * ratio)));
  const firstText = text.slice(0, cut).trimEnd();
  const secondText = text.slice(cut).trimStart();
  const trailing = {
    id: createUniqueSegmentId(segments),
    start: splitTime,
    end: segment.end,
    speaker: segment.speaker,
    text: secondText,
  };
  segment.end = splitTime;
  segment.text = firstText;
  segments.splice(targetIndex + 1, 0, trailing);
  searchCursor = null;
  clearSearchMatchHighlight();
  finishSegmentMutation(segments, targetIndex + 1, 'editor.rowSplit', { time: formatTimecode(splitTime) }, {
    scroll: true,
    focusText: true,
  });
}

function mergeSelectedWithNext() {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const segments = collectSegments();
  const targetIndex = currentSelectedSegmentIndex();
  const first = segments[targetIndex];
  const second = segments[targetIndex + 1];
  if (!first || !second) {
    setEditorStatus('editor.mergeUnavailable', {}, { kind: 'error' });
    return;
  }
  const firstValid = Number.isFinite(first.start) && Number.isFinite(first.end) && first.start >= 0 && first.end > first.start;
  const secondValid = Number.isFinite(second.start) && Number.isFinite(second.end) && second.start >= 0 && second.end > second.start;
  if (!firstValid || !secondValid) {
    setEditorStatus('editor.mergeInvalid', {}, { kind: 'error' });
    return;
  }
  const firstText = String(first.text || '').trimEnd();
  const secondText = String(second.text || '').trimStart();
  first.end = Math.max(first.end, second.end);
  first.text = firstText && secondText ? `${firstText}\n${secondText}` : firstText || secondText;
  if (!first.speaker) first.speaker = second.speaker;
  segments.splice(targetIndex + 1, 1);
  searchCursor = null;
  clearSearchMatchHighlight();
  finishSegmentMutation(segments, targetIndex, 'editor.rowsMerged', {}, { scroll: true });
}

function setSelectedSegmentTime(attribute) {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const segments = collectSegments();
  const targetIndex = currentSelectedSegmentIndex();
  if (!segments[targetIndex]) {
    setEditorStatus('editor.selectRowFirst', {}, { kind: 'error' });
    return;
  }
  const time = normalizePlaybackTime(preview.currentTime);
  segments[targetIndex][attribute] = time;
  searchCursor = null;
  clearSearchMatchHighlight();
  finishSegmentMutation(
    segments,
    targetIndex,
    attribute === 'start' ? 'editor.startUpdated' : 'editor.endUpdated',
    { time: formatTimecode(time) }
  );
}

function subtitleSearchMatches(query) {
  if (!query) return [];
  const matches = [];
  const expression = new RegExp(escapeRegularExpression(query), 'gi');
  for (const [rowIndex, segment] of collectSegments().entries()) {
    const text = String(segment.text || '');
    expression.lastIndex = 0;
    let match = expression.exec(text);
    while (match) {
      matches.push({ rowIndex, start: match.index, length: match[0].length });
      match = expression.exec(text);
    }
  }
  return matches;
}

function findSubtitleMatch(direction) {
  const query = subtitleFindInput.value;
  if (!query) {
    setEditorStatus('editor.findEmpty', {}, { kind: 'error' });
    return null;
  }
  const matches = subtitleSearchMatches(query);
  if (!matches.length) {
    searchCursor = null;
    clearSearchMatchHighlight();
    setEditorStatus('editor.noMatches', { query }, { kind: 'error' });
    return null;
  }
  let target = null;
  if (searchCursor && searchCursor.query === query) {
    if (direction > 0) {
      target = matches.find((match) => (
        match.rowIndex > searchCursor.rowIndex
        || (
          match.rowIndex === searchCursor.rowIndex
          && match.start >= searchCursor.start + Math.max(1, searchCursor.length)
        )
      ));
      if (!target) target = matches[0];
    } else {
      const preceding = matches.filter((match) => (
        match.rowIndex < searchCursor.rowIndex
        || (match.rowIndex === searchCursor.rowIndex && match.start < searchCursor.start)
      ));
      target = preceding.length ? preceding[preceding.length - 1] : matches[matches.length - 1];
    }
  } else {
    target = direction > 0 ? matches[0] : matches[matches.length - 1];
  }
  searchCursor = { query, ...target };
  selectSearchMatch(target);
  const position = matches.findIndex((match) => (
    match.rowIndex === target.rowIndex && match.start === target.start
  ));
  setEditorStatus('editor.matchStatus', { current: position + 1, total: matches.length });
  return target;
}

function replaceCurrentSubtitleMatch() {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const query = subtitleFindInput.value;
  if (!query) {
    setEditorStatus('editor.findEmpty', {}, { kind: 'error' });
    return;
  }
  const segments = collectSegments();
  const cursor = searchCursor && searchCursor.query === query ? searchCursor : findSubtitleMatch(1);
  if (!cursor) return;
  const segment = segments[cursor.rowIndex];
  const currentText = segment ? String(segment.text || '') : '';
  if (
    !segment
    || cursor.length !== query.length
    || currentText.slice(cursor.start, cursor.start + cursor.length).toLowerCase() !== query.toLowerCase()
  ) {
    const nextMatch = findSubtitleMatch(1);
    if (!nextMatch) return;
    replaceCurrentSubtitleMatch();
    return;
  }
  const replacement = subtitleReplaceInput.value;
  segment.text = currentText.slice(0, cursor.start) + replacement + currentText.slice(cursor.start + cursor.length);
  renderSegments(segments, { syncSpeakerNames: false });
  setSelectedSegment(cursor.rowIndex);
  recordEditorHistory();
  syncEditorDirtyFromDOM();
  selectSearchMatch({
    rowIndex: cursor.rowIndex,
    start: cursor.start,
    length: replacement.length,
  });
  searchCursor = {
    query,
    rowIndex: cursor.rowIndex,
    start: cursor.start,
    length: replacement.length,
  };
  setEditorStatus('editor.replacedOne');
}

function escapeRegularExpression(value) {
  return String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function replaceAllSubtitleMatches() {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const query = subtitleFindInput.value;
  if (!query) {
    setEditorStatus('editor.findEmpty', {}, { kind: 'error' });
    return;
  }
  const segments = collectSegments();
  const replacement = subtitleReplaceInput.value;
  const expression = new RegExp(escapeRegularExpression(query), 'gi');
  let replaced = 0;
  let firstChanged = -1;
  for (const [index, segment] of segments.entries()) {
    const text = String(segment.text || '');
    segment.text = text.replace(expression, () => {
      replaced += 1;
      return replacement;
    });
    if (firstChanged < 0 && segment.text !== text) firstChanged = index;
  }
  if (!replaced) {
    setEditorStatus('editor.noMatches', { query }, { kind: 'error' });
    return;
  }
  searchCursor = null;
  clearSearchMatchHighlight();
  finishSegmentMutation(segments, firstChanged, 'editor.replacedAll', { count: replaced }, {
    scroll: firstChanged >= 0,
  });
}

function replaceSpeakerEverywhere() {
  if (!currentJob) return;
  commitPendingEditorHistory();
  const source = batchSpeakerTarget.value;
  const replacement = batchSpeakerReplacement.value.trim();
  if (!source) {
    setEditorStatus('editor.speakerNone', {}, { kind: 'error' });
    return;
  }
  if (!replacement) {
    setEditorStatus('editor.speakerReplacementRequired', {}, { kind: 'error' });
    return;
  }
  if (source === replacement) {
    setEditorStatus('editor.speakerUnchanged', {}, { kind: 'error' });
    return;
  }
  const segments = collectSegments();
  let firstChanged = -1;
  let changed = 0;
  for (const [index, segment] of segments.entries()) {
    if (segment.speaker !== source) continue;
    segment.speaker = replacement;
    if (firstChanged < 0) firstChanged = index;
    changed += 1;
  }
  if (!changed) {
    setEditorStatus('editor.speakerNone', {}, { kind: 'error' });
    return;
  }
  const sourceName = speakerNameMap[source];
  if (sourceName && !speakerNameMap[replacement]) {
    speakerNameMap[replacement] = sourceName;
  }
  delete speakerNameMap[source];
  batchSpeakerReplacement.value = '';
  searchCursor = null;
  clearSearchMatchHighlight();
  finishSegmentMutation(segments, firstChanged, 'editor.speakerReplaced', { count: changed }, {
    scroll: firstChanged >= 0,
  });
}

function resetVideoStage() {
  assPlayRes = { x: 1920, y: 1080 };
  videoStage.style.width = '';
  videoStage.style.height = '';
  videoStage.style.aspectRatio = assPlayRes.x + ' / ' + assPlayRes.y;
}

function fitVideoStageToMedia() {
  const videoWidth = Number(preview.videoWidth || 0);
  const videoHeight = Number(preview.videoHeight || 0);
  const shell = videoStage.parentElement;
  if (!shell || videoWidth <= 0 || videoHeight <= 0) {
    resetVideoStage();
    updateSubtitlePreview();
    drawWaveform();
    return;
  }
  assPlayRes = { x: videoWidth, y: videoHeight };
  const maxWidth = shell.clientWidth || videoWidth;
  const maxHeight = previewFullscreen
    ? Math.max(200, Math.floor(window.innerHeight * 0.72))
    : Math.max(140, Math.floor(window.innerHeight * 0.28));
  const scale = Math.min(maxWidth / videoWidth, maxHeight / videoHeight);
  videoStage.style.width = Math.max(1, Math.floor(videoWidth * scale)) + 'px';
  videoStage.style.height = Math.max(1, Math.floor(videoHeight * scale)) + 'px';
  videoStage.style.aspectRatio = videoWidth + ' / ' + videoHeight;
  updateSubtitlePreview();
  drawWaveform();
}

function assScriptScale() {
  const playResY = Number(assPlayRes.y || preview.videoHeight || 0);
  if (playResY <= 0) return 1;
  return (videoStage.clientHeight || playResY) / playResY;
}

function schedulePreviewSync() {
  if (previewSyncRequest !== null || preview.paused || preview.ended) return;
  if (typeof preview.requestVideoFrameCallback === 'function' && Number(preview.videoWidth || 0) > 0) {
    previewSyncRequestKind = 'video';
    previewSyncRequest = preview.requestVideoFrameCallback((_now, metadata) => {
      previewSyncRequest = null;
      previewSyncRequestKind = null;
      const mediaTime = metadata && Number.isFinite(metadata.mediaTime) ? metadata.mediaTime : undefined;
      syncActiveSegment(mediaTime);
      schedulePreviewSync();
    });
    return;
  }
  previewSyncRequestKind = 'animation';
  previewSyncRequest = requestAnimationFrame(() => {
    previewSyncRequest = null;
    previewSyncRequestKind = null;
    syncActiveSegment();
    schedulePreviewSync();
  });
}

function stopPreviewSync() {
  if (previewSyncRequest === null) return;
  if (previewSyncRequestKind === 'video' && typeof preview.cancelVideoFrameCallback === 'function') {
    preview.cancelVideoFrameCallback(previewSyncRequest);
  } else {
    cancelAnimationFrame(previewSyncRequest);
  }
  previewSyncRequest = null;
  previewSyncRequestKind = null;
}

function syncActiveSegment(timeOverride, forceRender = false) {
  const time = Number.isFinite(timeOverride) ? timeOverride : Number(preview.currentTime || 0);
  updateWaveformFollow(time);
  const hasCachedSegments = waveformSegments.length > 0;
  const timedSegments = hasCachedSegments ? waveformSegments : collectSegments();
  const activeIndexes = activeSegmentIndexesAt(time, timedSegments);
  const index = activeIndexes.length ? activeIndexes[0] : -1;
  const activeSetChanged = setActiveSegment(index, true, activeIndexes);
  if (activeSetChanged || forceRender) {
    updateSubtitlePreview(hasCachedSegments ? collectSegments() : timedSegments, activeIndexes);
  }
  updatePlaybackClock();
  ensureWaveformFollow();
  if (!waveformFollowRaf) drawWaveform();
}

function setActiveSegment(index, shouldScroll, activeIndexes) {
  const normalizedIndexes = activeIndexes || (index >= 0 ? [index] : []);
  const nextIndexesKey = normalizedIndexes.join(',');
  if (index === activeSegmentIndex && nextIndexesKey === activeSegmentIndexesKey) return false;
  const previousIndex = activeSegmentIndex;
  const previousIndexes = activeSegmentIndexes;
  const activeSet = new Set(normalizedIndexes);
  activeSegmentIndex = index;
  activeSegmentIndexesKey = nextIndexesKey;
  activeSegmentIndexes = activeSet;
  const rows = tbody.querySelectorAll('tr');
  const touchedIndexes = new Set([
    previousIndex,
    index,
    ...previousIndexes,
    ...normalizedIndexes,
  ]);
  for (const rowIndex of touchedIndexes) {
    if (!Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= rows.length) continue;
    const tr = rows[rowIndex];
    const active = rowIndex === index;
    const overlap = activeSet.has(rowIndex);
    tr.classList.toggle('active', active);
    tr.classList.toggle('overlap', overlap && !active);
    resizeSegmentRow(tr, active);
    if (active && shouldScroll && followPlaybackToggle.checked) scrollSegmentRowIntoView(tr);
  }
  updateSegmentActionControls();
  if (!waveformFollowRaf) drawWaveform();
  return true;
}

function activeSegmentIndexesAt(time, segments) {
  const indexes = [];
  for (const [index, segment] of segments.entries()) {
    if (segmentContainsTime(segment, time)) indexes.push(index);
  }
  return indexes;
}

function segmentContainsTime(segment, time) {
  const start = Number(segment.start);
  const end = Number(segment.end);
  return Number.isFinite(start) && Number.isFinite(end) && start <= time && time < end;
}

function assignOverlapLanes(segments) {
  const lanes = new Array(segments.length).fill(0);
  const laneEnds = [];
  const indexed = segments
    .map((segment, index) => ({ segment, index }))
    .filter(({ segment }) => {
      const start = Number(segment.start);
      const end = Number(segment.end);
      return Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end > start;
    })
    .sort((a, b) => {
      const startDiff = Number(a.segment.start) - Number(b.segment.start);
      if (startDiff) return startDiff;
      const endDiff = Number(a.segment.end) - Number(b.segment.end);
      if (endDiff) return endDiff;
      return a.index - b.index;
    });

  for (const item of indexed) {
    const start = Number(item.segment.start);
    const end = Math.max(start, Number(item.segment.end));
    let lane = laneEnds.findIndex((laneEnd) => laneEnd <= start);
    if (lane < 0) {
      lane = laneEnds.length;
      laneEnds.push(end);
    } else {
      laneEnds[lane] = end;
    }
    lanes[item.index] = lane;
  }
  return lanes;
}

function scrollSegmentRowIntoView(tr) {
  const container = tr.closest('.table-wrap');
  if (!container) return;
  const stickyHeaderHeight = 30;
  const rowTop = tr.offsetTop;
  const rowBottom = rowTop + tr.offsetHeight;
  const viewTop = container.scrollTop + stickyHeaderHeight;
  const viewBottom = container.scrollTop + container.clientHeight;
  if (rowTop < viewTop) {
    container.scrollTop = Math.max(0, rowTop - stickyHeaderHeight - 4);
  } else if (rowBottom > viewBottom) {
    container.scrollTop = rowBottom - container.clientHeight + 8;
  }
}

function updateSubtitlePreview(segments, activeIndexes) {
  if (previewViewingOutput) {
    subtitleOverlay.classList.remove('visible');
    subtitleOverlay.replaceChildren();
    return;
  }
  segments = segments || collectSegments();
  activeIndexes = activeIndexes || activeSegmentIndexesAt(Number(preview.currentTime || 0), segments);
  const visibleIndexes = activeIndexes.filter((index) => segments[index] && segments[index].text);
  if (!visibleIndexes.length) {
    subtitleOverlay.classList.remove('visible');
    subtitleOverlay.replaceChildren();
    return;
  }
  const showSpeaker = document.querySelector('#showSpeaker').value === 'true';
  const useSpeakerColors = document.querySelector('#speakerColors').value === 'true';
  const fontSize = Math.max(12, Number(document.querySelector('#fontSize').value || 48));
  const marginV = Math.max(0, Number(document.querySelector('#marginV').value || 56));
  const scale = assScriptScale();
  subtitleOverlay.style.fontSize = Math.max(10, fontSize * scale / assFontLineHeightFactor) + 'px';
  subtitleOverlay.style.lineHeight = String(assFontLineHeightFactor);
  subtitleOverlay.style.webkitTextStroke = subtitleTextStroke(scale);
  subtitleOverlay.style.textShadow = subtitleTextShadow(scale);
  subtitleOverlay.replaceChildren();
  const lanes = assignOverlapLanes(segments);
  const laneStep = Math.max(1, fontSize) * scale;
  const baseMargin = Math.max(0, marginV * scale);
  visibleIndexes
    .sort((left, right) => lanes[left] - lanes[right] || Number(segments[left].start) - Number(segments[right].start) || left - right)
    .forEach((index) => {
      const segment = segments[index];
      const line = document.createElement('div');
      line.className = 'subtitle-line';
      line.textContent = showSpeaker && segment.speaker ? speakerDisplayName(segment.speaker) + ': ' + segment.text : segment.text;
      const color = useSpeakerColors ? speakerColor(segment.speaker, segments) : '#ffffff';
      line.style.color = color;
      line.style.webkitTextFillColor = color;
      line.style.bottom = baseMargin + lanes[index] * laneStep + 'px';
      line.dataset.lane = String(lanes[index]);
      subtitleOverlay.appendChild(line);
    });
  subtitleOverlay.classList.add('visible');
}

function subtitleTextStroke(scale) {
  return Math.max(1, 3 * scale) + 'px #000';
}

function subtitleTextShadow(scale) {
  const shadow = Math.max(0.5, 1 * scale);
  const blur = Math.max(1, 3 * scale);
  return `0 ${shadow}px ${blur}px rgba(0, 0, 0, 0.65)`;
}

function speakerColor(speaker, segments) {
  const speakers = [];
  for (const segment of segments) {
    if (segment.speaker && !speakers.includes(segment.speaker)) speakers.push(segment.speaker);
  }
  speakers.sort();
  const index = Math.max(0, speakers.indexOf(speaker || ''));
  return speakerPalette[index % speakerPalette.length];
}

function renderDownloads(status) {
  if (!currentJob) return;
  const links = [
    ['json', 'JSON'],
    ['srt', 'SRT'],
    ['ass', 'ASS'],
    ['transcript', t('outputs.transcript')]
  ];
  if (status === 'done' && hasRenderedOutput(currentJob)) links.push(['mp4', 'MP4']);
  downloads.innerHTML = links.map(([kind, label]) =>
    `<a href="${apiUrl(`api/jobs/${currentJob.id}/download?kind=${kind}`)}" target="_blank">${label}</a>`
  ).join('');
}

function decodingLabel(decoding) {
  const value = String(decoding || '');
  const key = `decoding.${value}`;
  const label = t(key);
  return label === key ? value : label;
}

function inferenceSummary(job) {
  const inference = job.inference || {};
  const parts = [];
  const windowValue = inference.window_seconds == null ? '—' : inference.window_seconds;
  const overlapValue = inference.overlap_seconds == null ? '—' : inference.overlap_seconds;
  const maxLengthValue = inference.max_length == null ? '—' : inference.max_length;
  parts.push(t('jobs.inference.window', { value: windowValue }));
  parts.push(t('jobs.inference.overlap', { value: overlapValue }));
  parts.push(t('jobs.inference.maxLength', { value: maxLengthValue }));
  if (inference.decoding) parts.push(decodingLabel(inference.decoding));
  if (inference.temperature != null) {
    parts.push(t('jobs.inference.temperature', { value: inference.temperature }));
  }
  if (inference.speaker_reid) parts.push(t('jobs.inference.speakerReid'));
  return parts.join(' · ');
}

function jobSummary(job) {
  return tokenUsageSummary(job) + ' · ' + inferenceSummary(job);
}

function parameterSummary(job) {
  return inferenceSummary(job);
}

function tokenUsageSummary(job) {
  const usage = job.usage || {};
  const inference = job.inference || {};
  const maxNewTokens = usage.max_new_tokens || inference.max_new_tokens || 0;
  let summary;
  if (usage.generated_tokens == null) {
    summary = t('usage.pending', { max: maxNewTokens });
  } else if (usage.windows_total) {
    const prompt = usage.prompt_tokens == null ? '' : t('usage.prompt', { prompt: usage.prompt_tokens });
    summary = t('usage.windows', {
      generated: usage.generated_tokens,
      total: usage.windows_total,
      completed: usage.windows_completed,
      attempts: usage.attempts || usage.windows_completed,
      prompt,
    });
  } else if (usage.windows_total == null && inference.window_seconds) {
    summary = t('usage.windowProgress', { generated: usage.generated_tokens });
  } else {
    const prompt = usage.prompt_tokens == null ? '' : t('usage.prompt', { prompt: usage.prompt_tokens });
    summary = t('usage.generated', { generated: usage.generated_tokens, max: maxNewTokens, prompt });
  }
  if (usage.speakers_before_reid != null && usage.speakers_after_reid != null) {
    summary += ' · ' + t('usage.speakers', {
      before: usage.speakers_before_reid,
      after: usage.speakers_after_reid,
      merged: Math.max(0, usage.speakers_before_reid - usage.speakers_after_reid),
    });
  }
  const speedText = formatTokenSpeed(jobAverageTokenSpeed(job));
  if (speedText) summary += ' · ' + t('usage.speed', { speed: speedText });
  else if (RUNNING_STATES.has(job.status)) summary += ' · ' + t('jobs.speedPending');
  return summary;
}

function truncationWarning(job) {
  const usage = job.usage || {};
  if (!usage.possibly_truncated) return '';
  return t('notice.truncatedLong');
}

function statusClass(status) {
  const running = RUNNING_STATES.has(status) ? ' running' : '';
  const tone = status === 'failed' ? ' bad' : status === 'done' ? ' ok' : '';
  return `pill${running}${tone}`;
}

function statusLabel(status) {
  const key = `status.${status}`;
  const label = t(key);
  return label === key ? t('status.unknown', { status }) : label;
}

function refreshLocalizedUI() {
  localeSelect.value = getLocale();
  renderRuntimeStatus();
  renderModelInfo(runtimeModelInfo);
  setSidebarCollapsed(document.body.classList.contains('sidebar-collapsed'), false);
  renderJobList();
  setSaveState(currentSaveState, currentSaveMessageKey, currentSaveMessageParams);

  if (rerunDraftJob) {
    importTitleEl.textContent = t('rerun.title');
    rerunSourceEl.textContent = t('rerun.source', { name: jobDisplayName(rerunDraftJob) });
    uploadBtn.textContent = t('actions.startRerun');
  } else {
    importTitleEl.textContent = t('actions.importMedia');
    uploadBtn.textContent = t('actions.startTranscription');
  }
  renderSelectedFileInfo(fileInput.files[0]);
  updateUploadButtonState();

  if (currentJob) {
    if (EDIT_STATES.has(currentJob.status)) {
      updateEditorChrome(currentJob, { preserveNotice: true });
      renderSpeakerMap(collectSegments());
      validateEditorSegments();
      renderEditorStatus();
      updateSegmentActionControls();
      updateSubtitlePreview();
    } else {
      showProcessing(currentJob);
    }
  } else if (!processingView.classList.contains('is-hidden') && processNameEl.textContent) {
    processTitleEl.textContent = t('processing.creating');
    if (activeSubmission && activeSubmission.kind === 'upload') {
      processMetaEl.textContent = t('processing.uploadProgress', {
        percent: Math.round(activeSubmission.progressPercent),
      });
    } else {
      processMetaEl.textContent = t('processing.startingRerun');
    }
  }
  renderImportError();
  renderPreviewError();
  renderTaskNotice();
  updateFindToggleLabel();
  if (waveformStatusKey) waveformStatusEl.textContent = t(waveformStatusKey);
  updateWaveformZoomLabel();
  updatePlaybackControls();
  waveformBaseDirty = true;
  drawWaveform();
}

function escapeHtml(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

await initI18n();
localeSelect.value = getLocale();
restoreSidebarState();
applyViewportSidebarPolicy();
renderJobList();
setSaveState('saved', 'save.saved');
updatePlaybackControls();
renderSelectedFileInfo(fileInput.files[0]);
updateUploadButtonState();
refreshRuntime();
refreshJobs({
  selectLatest: true,
  linkedJobId: selectedJobIdFromUrl(),
});
