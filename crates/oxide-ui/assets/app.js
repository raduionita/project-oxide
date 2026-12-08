import { renderMarkdown } from './markdown.js';

const WINDOW_THRESHOLD = 40;
const WINDOW_SIZE = 24;
const POLL_INTERVAL = 2000;
const REASONING_LEVELS = ['none', 'low', 'medium', 'high', 'xhigh', 'max'];

const els = {
  banner: document.getElementById('banner'),
  connectionStatus: document.getElementById('connection-status'),
  sidebar: document.getElementById('sidebar'),
  sidebarToggle: document.getElementById('sidebar-toggle'),
  newChatButton: document.getElementById('new-chat-button'),
  chatWarnings: document.getElementById('chat-warnings'),
  chatList: document.getElementById('chat-list'),
  sessionsEmpty: document.getElementById('sessions-empty'),
  transcript: document.getElementById('transcript'),
  transcriptWindow: document.getElementById('transcript-window'),
  transcriptEmpty: document.getElementById('transcript-empty'),
  jumpLatest: document.getElementById('jump-latest'),
  composerStatus: document.getElementById('composer-status'),
  composer: document.getElementById('composer'),
  composerHint: document.getElementById('composer-hint'),
  sendButton: document.getElementById('send-button'),
  stopButton: document.getElementById('stop-button'),
  modelSelect: document.getElementById('model-select'),
  modelState: document.getElementById('model-state'),
  reasoningSelect: document.getElementById('reasoning-select'),
  refreshButton: document.getElementById('refresh-button'),
  usagePp: document.getElementById('usage-pp'),
  usageTtft: document.getElementById('usage-ttft'),
  usageTg: document.getElementById('usage-tg'),
  usageRam: document.getElementById('usage-ram'),
  usageTokens: document.getElementById('usage-tokens'),
  usageRequests: document.getElementById('usage-requests'),
  usageMeta: document.getElementById('usage-meta'),
  serverStatus: document.getElementById('server-status'),
  serverModel: document.getElementById('server-model'),
  serverContext: document.getElementById('server-context'),
  serverActive: document.getElementById('server-active'),
};

let localSequence = 0;

const state = {
  startup: true,
  authFailed: false,
  serverLost: false,
  reconnecting: false,
  refreshing: false,
  refreshPromise: null,
  modelsLoading: false,
  modelLoading: false,
  modelLoadingName: null,
  modelsPinned: false,
  modelsStatus: 'idle',
  settings: { version: 1, reasoning: 'high', last_model: null },
  settingsIsDefault: true,
  reasoningTouched: false,
  meta: null,
  models: [],
  activeModel: null,
  chats: [],
  warnings: [],
  activeChatId: null,
  chat: null,
  messages: [],
  windowStart: 0,
  autoScroll: true,
  lastScrollTop: 0,
  streaming: false,
  abortController: null,
  stopRequested: false,
  activeAssistantLocal: null,
  pendingStreamMessage: null,
  streamScheduled: false,
  messageElements: new Map(),
  banner: null,
  bannerTimer: null,
  composing: false,
};

function normalizeReasoning(value) {
  const raw = String(value ?? '').trim().toLowerCase();
  const normalized = raw === 'off' ? 'none' : raw;
  return REASONING_LEVELS.includes(normalized) ? normalized : null;
}

function nextLocalKey(prefix) {
  localSequence += 1;
  return `${prefix}-${localSequence}`;
}

function makeLocalMessage(role, content) {
  const now = Date.now();
  return {
    localKey: nextLocalKey('local'),
    id: null,
    role,
    content,
    reasoning: '',
    model: null,
    reasoning_effort: null,
    created_at: now,
    updated_at: now,
    usage: null,
    state: role === 'assistant' ? 'streaming' : 'complete',
    error: null,
  };
}

function normalizeMessage(message) {
  return {
    ...message,
    localKey: message.id || nextLocalKey('srv'),
    role: message.role || 'assistant',
    content: message.content || '',
    reasoning: message.reasoning || '',
    state: message.state || 'complete',
    error: message.error || null,
    usage: message.usage || null,
  };
}

function formatBytes(bytes) {
  const value = Number(bytes);
  if (!Number.isFinite(value) || value < 0) {
    return '-';
  }
  if (value >= 1024 ** 3) {
    return `${(value / 1024 ** 3).toFixed(2)} GiB`;
  }
  if (value >= 1024 ** 2) {
    return `${(value / 1024 ** 2).toFixed(1)} MiB`;
  }
  if (value >= 1024) {
    return `${(value / 1024).toFixed(1)} KiB`;
  }
  return `${Math.round(value)} B`;
}

function formatTps(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${number.toFixed(1)} tok/s` : '-';
}

function formatMs(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return '-';
  }
  if (number >= 1000) {
    return `${(number / 1000).toFixed(2)} s`;
  }
  return `${number.toFixed(0)} ms`;
}

function formatContext(value) {
  const number = Number(value);
  if (!Number.isFinite(number) || number <= 0) {
    return '-';
  }
  if (number >= 1024) {
    return `${Math.round(number / 1024)}K`;
  }
  return String(number);
}

function parseErrorText(text) {
  const trimmed = String(text ?? '').trim();
  if (!trimmed) {
    return '';
  }
  try {
    const data = JSON.parse(trimmed);
    if (data && data.error) {
      if (typeof data.error === 'string') {
        return data.error;
      }
      if (typeof data.error.message === 'string') {
        return data.error.message;
      }
    }
    if (typeof data?.message === 'string') {
      return data.message;
    }
  } catch {
    return trimmed.slice(0, 1000);
  }
  return trimmed.slice(0, 1000);
}

async function readErrorResponse(response) {
  let text = '';
  try {
    text = await response.text();
  } catch {
    text = '';
  }
  const parsed = parseErrorText(text);
  return parsed || `Request failed (${response.status}).`;
}

function stripBootstrapToken() {
  try {
    const url = new URL(window.location.href);
    if (url.searchParams.has('token')) {
      url.searchParams.delete('token');
      const clean = `${url.pathname}${url.search}${url.hash}`;
      window.history.replaceState({}, document.title, clean);
    }
  } catch {
    // Malformed URLs simply keep their current form.
  }
}

function renderBanner() {
  let banner = null;
  if (state.serverLost && !state.authFailed) {
    banner = { kind: 'error', message: 'Inference server unavailable. Reconnecting...' };
  } else if (state.banner) {
    banner = state.banner;
  } else if (state.startup) {
    banner = { kind: 'info', message: 'Starting Oxide...' };
  } else if (state.modelLoading) {
    banner = {
      kind: 'warning',
      message: state.modelLoadingName ? `Loading model ${state.modelLoadingName}...` : 'Loading model...',
    };
  } else if ((state.meta?.status || state.meta?.phase) === 'loading') {
    banner = { kind: 'warning', message: 'Loading model...' };
  }
  if (!banner) {
    els.banner.hidden = true;
    els.banner.textContent = '';
    els.banner.className = 'banner';
    return;
  }
  els.banner.hidden = false;
  els.banner.className = `banner ${banner.kind}`;
  els.banner.textContent = banner.message;
}

function showBanner(kind, message, timeoutMs = 0) {
  if (state.bannerTimer !== null) {
    window.clearTimeout(state.bannerTimer);
    state.bannerTimer = null;
  }
  state.banner = { kind, message };
  renderBanner();
  if (timeoutMs > 0) {
    state.bannerTimer = window.setTimeout(() => {
      if (state.banner && state.banner.message === message) {
        state.banner = null;
        state.bannerTimer = null;
        renderBanner();
      }
    }, timeoutMs);
  }
}

function clearBanner() {
  if (state.bannerTimer !== null) {
    window.clearTimeout(state.bannerTimer);
    state.bannerTimer = null;
  }
  state.banner = null;
  renderBanner();
}

function handleAuthFailure() {
  state.authFailed = true;
  state.serverLost = false;
  state.reconnecting = false;
  showBanner('error', 'Authentication failed. Reopen the UI using its local bootstrap URL.', 0);
  updateControls();
}

function reasoningSupported() {
  const model = state.meta?.model;
  return Boolean(model && (model.reasoning_supported === true || model.reasoning === true));
}

function isModelReady() {
  if (state.startup || state.serverLost || state.authFailed || state.modelLoading) {
    return false;
  }
  const status = state.meta?.status || state.meta?.phase || 'ready';
  if (status === 'loading' || status === 'idle' || status === 'error') {
    return false;
  }
  return Boolean(state.activeModel || state.meta?.model?.id);
}

function serverDefaultReasoning() {
  return normalizeReasoning(state.meta?.capabilities?.reasoning_default) || 'high';
}

function effectiveReasoning() {
  if (!reasoningSupported()) {
    return 'none';
  }
  return (
    normalizeReasoning(els.reasoningSelect.value) ||
    normalizeReasoning(state.settings.reasoning) ||
    serverDefaultReasoning()
  );
}


function updateReasoningOptions() {
  const advertised = Array.isArray(state.meta?.capabilities?.reasoning_levels)
    ? state.meta.capabilities.reasoning_levels
        .map(normalizeReasoning)
        .filter(Boolean)
    : [];
  const levels = advertised.length > 0 ? advertised : REASONING_LEVELS;
  let current;
  if (state.reasoningTouched) {
    current = normalizeReasoning(els.reasoningSelect.value);
  } else if (state.settingsIsDefault) {
    current = serverDefaultReasoning();
  } else {
    current =
      normalizeReasoning(state.settings.reasoning) ||
      normalizeReasoning(els.reasoningSelect.value) ||
      serverDefaultReasoning();
  }
  current = current || serverDefaultReasoning();
  els.reasoningSelect.innerHTML = '';
  for (const level of levels) {
    const option = document.createElement('option');
    option.value = level;
    option.textContent = `Reasoning: ${level}`;
    els.reasoningSelect.append(option);
  }
  const fallback = levels.includes(serverDefaultReasoning()) ? serverDefaultReasoning() : levels[0];
  els.reasoningSelect.value = levels.includes(current) ? current : fallback;
}

function applyUsageMetrics(usage) {
  if (!usage || typeof usage !== 'object') {
    return;
  }
  if (usage.pp_tps !== undefined) {
    els.usagePp.textContent = formatTps(usage.pp_tps);
  }
  if (usage.ttft_ms !== undefined) {
    els.usageTtft.textContent = formatMs(usage.ttft_ms);
  }
  if (usage.tg_tps !== undefined) {
    els.usageTg.textContent = formatTps(usage.tg_tps);
  }
  if (usage.prompt_tokens !== undefined || usage.completion_tokens !== undefined) {
    els.usageTokens.textContent = `${usage.prompt_tokens ?? 0} / ${usage.completion_tokens ?? 0}`;
  }
}

function applyUsageResponse(data) {
  if (!data || typeof data !== 'object') {
    return;
  }
  const last = data.last || data.usage;
  if (last) {
    applyUsageMetrics(last);
  }
  const live = data.live || data.memory;
  const ram = live?.ram_bytes ?? data.memory?.ram_bytes;
  if (ram !== undefined && ram !== null) {
    els.usageRam.textContent = formatBytes(ram);
  }
  const requests = data.totals?.requests ?? data.counters?.requests;
  if (requests !== undefined && requests !== null) {
    els.usageRequests.textContent = String(requests);
  }
  const active = live?.active_requests ?? data.busy;
  const model = data.model || state.meta?.model?.id || state.activeModel || '-';
  els.usageMeta.textContent = `busy ${active ?? 0} - model ${model}`;
  if (active !== undefined && active !== null) {
    els.serverActive.textContent = String(active);
  }
}

function renderServerPanel() {
  const meta = state.meta;
  if (state.authFailed) {
    els.serverStatus.textContent = 'auth failed';
  } else if (state.serverLost) {
    els.serverStatus.textContent = 'lost';
  } else if (state.startup) {
    els.serverStatus.textContent = 'starting';
  } else {
    els.serverStatus.textContent = String(meta?.status || meta?.phase || 'unknown');
  }
  els.serverModel.textContent = state.activeModel || meta?.model?.id || '-';
  const context = meta?.model?.context ?? meta?.model?.max_context ?? meta?.model?.context_length;
  els.serverContext.textContent = context !== undefined && context !== null ? formatContext(context) : '-';
  if (meta?.engine?.slots !== undefined && meta?.engine?.slots !== null && !state.streaming) {
    els.serverActive.textContent = String(meta.engine.slots);
  }
}

function renderModels() {
  const select = els.modelSelect;
  const list = Array.isArray(state.models) ? state.models : [];
  const selected = state.activeModel || state.meta?.model?.id || select.value || '';

  if (state.modelsLoading && list.length === 0) {
    select.replaceChildren();
    const option = document.createElement('option');
    option.value = '';
    option.textContent = 'Loading models...';
    select.append(option);
    return;
  }

  select.replaceChildren();
  if (list.length === 0) {
    const option = document.createElement('option');
    option.value = selected;
    option.textContent = selected ? `${selected} (active)` : 'No models available';
    select.append(option);
    return;
  }

  let foundSelected = false;
  for (const model of list) {
    const id = model.id || model.name || '';
    if (!id) {
      continue;
    }
    const unavailable = model.available === false || model.status === 'unavailable';
    const option = document.createElement('option');
    option.value = id;
    option.textContent = unavailable ? `${id} (unavailable)` : id;
    option.disabled = unavailable;
    if (id === selected) {
      option.selected = true;
      foundSelected = true;
    }
    select.append(option);
  }
  if (selected && !foundSelected) {
    const option = document.createElement('option');
    option.value = selected;
    option.textContent = `${selected} (active)`;
    option.selected = true;
    select.prepend(option);
  }
  if (!selected && select.options.length > 0) {
    select.selectedIndex = 0;
  }
}

function updateJumpLatest() {
  els.jumpLatest.hidden = !(state.messages.length > 0 && !state.autoScroll);
}

function updateControls() {
  const status = state.meta?.status || state.meta?.phase || '';
  const modelLoading = state.modelLoading || status === 'loading' || state.modelsStatus === 'loading';

  let connectionText = 'Connected';
  let connectionClass = 'connection ready';
  if (state.authFailed) {
    connectionText = 'Auth failed';
    connectionClass = 'connection lost';
  } else if (state.startup) {
    connectionText = 'Starting...';
    connectionClass = 'connection startup';
  } else if (state.serverLost) {
    connectionText = state.reconnecting ? 'Reconnecting...' : 'Server lost';
    connectionClass = 'connection lost';
  } else if (modelLoading) {
    connectionText = 'Loading model...';
    connectionClass = 'connection busy';
  } else if (state.reconnecting) {
    connectionText = 'Reconnecting...';
    connectionClass = 'connection busy';
  }
  els.connectionStatus.textContent = connectionText;
  els.connectionStatus.className = connectionClass;

  let chip = 'ready';
  if (state.startup || state.modelsLoading) {
    chip = 'loading';
  } else if (modelLoading || state.streaming) {
    chip = 'busy';
  } else if (state.modelsPinned) {
    chip = 'pinned';
  } else if (state.serverLost || state.authFailed) {
    chip = 'unavailable';
  } else if (state.models.length === 0 && !state.activeModel) {
    chip = 'unavailable';
  } else if (state.models.length > 0 && state.models.every((model) => model.available === false)) {
    chip = 'unavailable';
  }
  els.modelState.textContent = chip;
  els.modelState.className = `chip state-${chip}`;

  const ready = isModelReady();
  const busy = state.streaming || modelLoading;
  const reasoningOk = reasoningSupported();

  els.modelSelect.disabled =
    state.startup ||
    state.modelsLoading ||
    state.serverLost ||
    state.authFailed ||
    state.modelsPinned ||
    busy ||
    (state.models.length === 0 && !state.activeModel);
  els.modelSelect.title = state.modelsPinned ? 'Model is pinned by server adapters' : '';

  els.reasoningSelect.disabled = !reasoningOk || busy || !ready || state.serverLost || state.authFailed;
  els.reasoningSelect.title = reasoningOk ? '' : 'Reasoning effort is not supported by the active model';

  els.refreshButton.disabled = state.refreshing || state.streaming;
  els.refreshButton.textContent = state.refreshing ? 'Refreshing...' : 'Refresh';
  els.newChatButton.disabled = state.streaming;
  const trimmedComposer = els.composer.value.trim();
  const newCommand = trimmedComposer === '/new';
  els.sendButton.disabled =
    state.streaming ||
    state.authFailed ||
    (!newCommand && (!ready || trimmedComposer === ''));
  els.stopButton.hidden = !state.streaming;
  els.stopButton.disabled = !state.streaming;
  els.composer.disabled = state.authFailed;
  for (const button of els.chatList.querySelectorAll('button')) {
    button.disabled = state.streaming;
  }

  let composerStatus = 'Ready.';
  if (state.authFailed) {
    composerStatus = 'Authentication failed. Reopen the UI using its local bootstrap URL.';
  } else if (state.startup) {
    composerStatus = 'Starting Oxide...';
  } else if (state.serverLost) {
    composerStatus = 'Inference server unavailable. Reconnecting...';
  } else if (state.streaming) {
    composerStatus = 'Generating reply. Use Stop to cancel.';
  } else if (modelLoading) {
    composerStatus = state.modelLoadingName ? `Loading model ${state.modelLoadingName}...` : 'Loading model...';
  } else if (!ready) {
    composerStatus = 'Select and load a model to start.';
  } else if (state.messages.length === 0) {
    composerStatus = 'New chat. Type a message or /new.';
  }
  els.composerStatus.textContent = composerStatus;

  let hint = 'Enter to send, Shift+Enter for a newline. /new starts a new chat.';
  if (state.serverLost) {
    hint = 'Draft text stays here while the inference server reconnects.';
  } else if (state.streaming) {
    hint = 'Stop cancels the current reply. Sending is disabled while generating.';
  } else if (!ready && !state.startup && !state.authFailed) {
    hint = 'Choose a model in the header; conversations stay saved locally.';
  }
  els.composerHint.textContent = hint;

  renderBanner();
  renderServerPanel();
  updateJumpLatest();
}

function createMessageElement(message) {
  const article = document.createElement('article');
  article.dataset.key = message.localKey;

  const header = document.createElement('div');
  header.className = 'message-header';
  const role = document.createElement('span');
  role.className = 'message-role';
  header.append(role);

  const reasoning = document.createElement('details');
  reasoning.className = 'reasoning';
  reasoning.hidden = true;
  const summary = document.createElement('summary');
  summary.textContent = 'Reasoning';
  const reasoningBody = document.createElement('div');
  reasoningBody.className = 'reasoning-body message-body';
  reasoning.append(summary, reasoningBody);

  const content = document.createElement('div');
  content.className = 'message-content message-body';

  const errorBox = document.createElement('div');
  errorBox.className = 'message-error';
  errorBox.hidden = true;

  article.append(header, reasoning, content, errorBox);
  article._refs = {
    role,
    header,
    reasoning,
    summary,
    reasoningBody,
    content,
    errorBox,
    headerKey: null,
    reasoningText: null,
    contentText: null,
  };
  updateMessageElement(article, message);
  return article;
}

function updateMessageElement(element, message) {
  const refs = element._refs;
  if (!refs) {
    return;
  }
  const headerKey = `${message.role}|${message.model || ''}|${message.state || ''}`;
  if (refs.headerKey !== headerKey) {
    refs.headerKey = headerKey;
    element.className = `message ${message.role}${message.state && message.state !== 'complete' ? ` state-${message.state}` : ''}`;
    refs.header.replaceChildren();
    refs.role.textContent =
      message.role === 'user' ? 'You' : message.model ? `Oxide - ${message.model}` : 'Oxide';
    refs.header.append(refs.role);
    if (message.role === 'assistant' && message.state && message.state !== 'complete') {
      const labels = { streaming: 'Streaming', interrupted: 'Interrupted', error: 'Error' };
      const label = labels[message.state];
      if (label) {
        const badge = document.createElement('span');
        badge.className = `badge badge-${message.state}`;
        badge.textContent = label;
        refs.header.append(badge);
      }
    }
  }

  const hasReasoning = typeof message.reasoning === 'string' && message.reasoning.trim().length > 0;
  refs.reasoning.hidden = !hasReasoning;
  if (hasReasoning) {
    refs.summary.textContent = message.state === 'streaming' ? 'Reasoning (streaming)' : 'Reasoning';
    if (refs.reasoningText !== message.reasoning) {
      refs.reasoningText = message.reasoning;
      renderMarkdown(message.reasoning, refs.reasoningBody);
    }
  } else {
    refs.reasoningText = null;
    refs.reasoning.open = false;
  }

  const contentText = message.content || '';
  if (refs.contentText !== contentText) {
    refs.contentText = contentText;
    renderMarkdown(contentText, refs.content);
  }

  let errorText = '';
  if (message.error && String(message.error).trim()) {
    errorText = String(message.error).trim();
  } else if (message.state === 'error') {
    errorText = 'Generation failed.';
  }
  if (errorText) {
    refs.errorBox.hidden = false;
    refs.errorBox.textContent = errorText;
  } else {
    refs.errorBox.hidden = true;
    refs.errorBox.textContent = '';
  }
}

function renderTranscript({ preserveScroll = false } = {}) {
  const total = state.messages.length;
  if (total <= WINDOW_THRESHOLD) {
    state.windowStart = 0;
  } else if (state.windowStart < 0) {
    state.windowStart = 0;
  } else if (state.windowStart > total - 1) {
    state.windowStart = Math.max(0, total - WINDOW_SIZE);
  }

  const oldHeight = els.transcript.scrollHeight;
  const oldTop = els.transcript.scrollTop;
  els.transcriptWindow.replaceChildren();
  state.messageElements = new Map();

  if (total === 0) {
    els.transcriptEmpty.hidden = false;
    els.transcriptWindow.hidden = true;
    updateJumpLatest();
    return;
  }

  els.transcriptEmpty.hidden = true;
  els.transcriptWindow.hidden = false;
  const fragment = document.createDocumentFragment();

  if (state.windowStart > 0) {
    const earlier = document.createElement('button');
    earlier.type = 'button';
    earlier.className = 'button ghost load-earlier';
    earlier.textContent = `Show earlier messages (${state.windowStart})`;
    earlier.setAttribute('aria-label', `Show ${state.windowStart} earlier messages`);
    earlier.addEventListener('click', loadEarlierMessages);
    fragment.append(earlier);
  }

  for (let index = state.windowStart; index < total; index += 1) {
    const message = state.messages[index];
    const element = createMessageElement(message);
    state.messageElements.set(message.localKey, element);
    fragment.append(element);
  }
  els.transcriptWindow.append(fragment);

  if (preserveScroll) {
    els.transcript.scrollTop = oldTop + (els.transcript.scrollHeight - oldHeight);
  } else if (state.autoScroll) {
    els.transcript.scrollTop = els.transcript.scrollHeight;
  }
  updateJumpLatest();
}

function loadEarlierMessages() {
  if (state.windowStart <= 0) {
    return;
  }
  state.windowStart = Math.max(0, state.windowStart - WINDOW_SIZE);
  state.autoScroll = false;
  renderTranscript({ preserveScroll: true });
  updateJumpLatest();
}

function updateMessageInPlace(message) {
  const element = state.messageElements.get(message.localKey);
  if (element) {
    updateMessageElement(element, message);
  }
  if (state.autoScroll) {
    els.transcript.scrollTop = els.transcript.scrollHeight;
  }
  updateJumpLatest();
}

function scheduleMessageUpdate(message) {
  state.pendingStreamMessage = message;
  if (state.streamScheduled) {
    return;
  }
  state.streamScheduled = true;
  const run = () => {
    state.streamScheduled = false;
    const pending = state.pendingStreamMessage;
    state.pendingStreamMessage = null;
    if (pending) {
      updateMessageInPlace(pending);
    }
  };
  if (typeof window.requestAnimationFrame === 'function') {
    window.requestAnimationFrame(run);
  } else {
    window.setTimeout(run, 32);
  }
}

function flushMessageUpdate(message) {
  state.pendingStreamMessage = null;
  updateMessageInPlace(message);
}

function renderSidebar() {
  els.chatList.replaceChildren();
  const fragment = document.createDocumentFragment();
  for (const chat of state.chats) {
    const item = document.createElement('li');
    item.className = `chat-item${chat.id === state.activeChatId ? ' selected' : ''}`;

    const openButton = document.createElement('button');
    openButton.type = 'button';
    openButton.className = 'chat-select';
    openButton.disabled = state.streaming;
    openButton.setAttribute('aria-label', `Open chat ${chat.title || 'New chat'}`);
    if (chat.id === state.activeChatId) {
      openButton.setAttribute('aria-current', 'true');
    }
    const title = document.createElement('span');
    title.className = 'chat-title';
    title.textContent = chat.title || 'New chat';
    const meta = document.createElement('span');
    meta.className = 'chat-meta';
    const modelText = chat.model ? ` - ${chat.model}` : '';
    meta.textContent = `${chat.message_count ?? 0} messages${modelText}`;
    openButton.append(title, meta);
    openButton.addEventListener('click', () => {
      closeSidebarMobile();
      openChat(chat.id).catch(() => {});
    });

    const deleteButton = document.createElement('button');
    deleteButton.type = 'button';
    deleteButton.className = 'chat-delete';
    deleteButton.disabled = state.streaming;
    deleteButton.textContent = 'Delete';
    deleteButton.setAttribute('aria-label', `Delete chat ${chat.title || 'New chat'}`);
    deleteButton.addEventListener('click', (event) => {
      event.stopPropagation();
      deleteChat(chat.id).catch(() => {});
    });

    item.append(openButton, deleteButton);
    fragment.append(item);
  }
  els.chatList.append(fragment);

  const warnings = state.warnings || [];
  els.chatWarnings.hidden = warnings.length === 0;
  els.chatWarnings.replaceChildren();
  for (const warning of warnings) {
    const line = document.createElement('div');
    line.textContent = `${warning.file}: ${warning.message}`;
    els.chatWarnings.append(line);
  }
  els.sessionsEmpty.hidden = state.chats.length > 0;
}

function syncComposerRows() {
  const text = els.composer.value;
  const lines = text ? text.split('\n').length : 1;
  els.composer.rows = Math.min(6, Math.max(1, lines));
}

function focusComposer() {
  if (window.matchMedia && window.matchMedia('(max-width: 760px)').matches) {
    return;
  }
  try {
    els.composer.focus({ preventScroll: true });
  } catch {
    els.composer.focus();
  }
}

function openSidebarMobile() {
  els.sidebar.classList.add('open');
  els.sidebarToggle.setAttribute('aria-expanded', 'true');
}

function closeSidebarMobile() {
  els.sidebar.classList.remove('open');
  els.sidebarToggle.setAttribute('aria-expanded', 'false');
}

function toggleSidebar() {
  if (els.sidebar.classList.contains('open')) {
    closeSidebarMobile();
  } else {
    openSidebarMobile();
  }
}

async function refreshSettings() {
  try {
    const response = await fetch('/api/settings', { credentials: 'same-origin', cache: 'no-store' });
    if (response.status === 401) {
      handleAuthFailure();
      return;
    }
    if (!response.ok) {
      return;
    }
    const settings = await response.json();
    state.settingsIsDefault = Boolean(settings._is_default);
    state.settings = { ...state.settings, ...settings };
    delete state.settings._is_default;
    updateReasoningOptions();
    const reasoning = normalizeReasoning(state.settings.reasoning);
    if (reasoning) {
      state.settings.reasoning = reasoning;
      els.reasoningSelect.value = reasoning;
    }
    updateControls();
  } catch {
    // Settings are optional during a transient network failure.
  }
}

async function saveSettings() {
  try {
    const response = await fetch('/api/settings', {
      method: 'PUT',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(state.settings),
    });
    if (response.status === 401) {
      handleAuthFailure();
      return;
    }
    if (!response.ok) {
      const message = await readErrorResponse(response);
      showBanner('warning', message || 'Could not save settings.', 4000);
      return;
    }
    state.settings = { ...state.settings, ...(await response.json()) };
  } catch {
    showBanner('warning', 'Could not save settings.', 4000);
  }
}

async function refreshChats() {
  try {
    const response = await fetch('/api/chats', { credentials: 'same-origin', cache: 'no-store' });
    if (response.status === 401) {
      handleAuthFailure();
      return;
    }
    if (!response.ok) {
      return;
    }
    const data = await response.json();
    state.chats = Array.isArray(data.chats) ? data.chats : [];
    state.warnings = Array.isArray(data.warnings) ? data.warnings : [];
    renderSidebar();
    updateControls();
  } catch {
    // Sidebar refresh failures never clear the current chat.
  }
}

async function refreshServer() {
  if (state.refreshPromise) {
    return state.refreshPromise;
  }
  state.modelsLoading = true;
  state.reconnecting = state.serverLost;
  updateControls();
  renderModels();

  const task = (async () => {
    try {
      const [metaResponse, modelsResponse, usageResponse] = await Promise.all([
        fetch('/api/meta', { credentials: 'same-origin', cache: 'no-store' }),
        fetch('/api/models', { credentials: 'same-origin', cache: 'no-store' }),
        fetch('/api/usage', { credentials: 'same-origin', cache: 'no-store' }),
      ]);
      if ([metaResponse, modelsResponse, usageResponse].some((response) => response.status === 401)) {
        handleAuthFailure();
        return;
      }
      if (!metaResponse.ok || !modelsResponse.ok || !usageResponse.ok) {
        throw new Error('inference server unavailable');
      }
      const meta = await metaResponse.json();
      const models = await modelsResponse.json();
      const usage = await usageResponse.json();
      const wasLost = state.serverLost;
      state.meta = meta;
      updateReasoningOptions();
      state.models = Array.isArray(models?.models) ? models.models : [];
      state.modelsPinned = Boolean(models?.pinned || meta?.pinned);
      state.modelsStatus = models?.status || meta?.status || 'ready';
      state.activeModel = models?.active || meta?.model?.id || meta?.active_model?.id || null;
      state.serverLost = false;
      state.reconnecting = false;
      state.authFailed = false;
      applyUsageResponse(usage);
      if (wasLost) {
        showBanner('success', 'Reconnected to the inference server.', 3000);
      }
    } catch {
      if (!state.authFailed) {
        state.serverLost = true;
        state.reconnecting = false;
      }
    } finally {
      state.modelsLoading = false;
      state.startup = false;
      state.reconnecting = false;
      renderModels();
      updateControls();
    }
  })();

  state.refreshPromise = task.finally(() => {
    state.refreshPromise = null;
  });
  return state.refreshPromise;
}

async function refreshUsage() {
  if (state.refreshing || state.startup || state.authFailed) {
    return;
  }
  try {
    const response = await fetch('/api/usage', { credentials: 'same-origin', cache: 'no-store' });
    if (response.status === 401) {
      handleAuthFailure();
      return;
    }
    if (!response.ok) {
      if (!state.serverLost) {
        state.serverLost = true;
        state.reconnecting = false;
        updateControls();
      }
      return;
    }
    const data = await response.json();
    if (state.serverLost) {
      await refreshServer();
      return;
    }
    applyUsageResponse(data);
    renderServerPanel();
  } catch {
    if (!state.authFailed) {
      state.serverLost = true;
      state.reconnecting = false;
      updateControls();
    }
  }
}

async function tick() {
  if (state.startup || state.authFailed || state.refreshing) {
    return;
  }
  if (state.serverLost) {
    await refreshServer();
    return;
  }
  const status = state.meta?.status || state.meta?.phase;
  if (status === 'loading' && !state.modelLoading) {
    await refreshServer();
    return;
  }
  await refreshUsage();
}

function startPolling() {
  window.setInterval(() => {
    tick().catch(() => {});
  }, POLL_INTERVAL);
}

async function openChat(id, { quiet = false } = {}) {
  if (!id || state.streaming) {
    return false;
  }
  try {
    const response = await fetch(`/api/chats/${encodeURIComponent(id)}`, {
      credentials: 'same-origin',
      cache: 'no-store',
    });
    if (response.status === 401) {
      handleAuthFailure();
      return false;
    }
    if (!response.ok) {
      throw new Error(await readErrorResponse(response));
    }
    const chat = await response.json();
    if (state.streaming) {
      return false;
    }
    state.activeChatId = chat.id;
    state.chat = chat;
    state.messages = Array.isArray(chat.messages) ? chat.messages.map(normalizeMessage) : [];
    const reasoning = normalizeReasoning(chat.reasoning);
    if (reasoning) {
      els.reasoningSelect.value = reasoning;
    }
    state.windowStart =
      state.messages.length > WINDOW_THRESHOLD
        ? Math.max(0, state.messages.length - WINDOW_SIZE)
        : 0;
    state.autoScroll = true;
    state.activeAssistantLocal = null;
    state.pendingStreamMessage = null;
    renderTranscript();
    renderSidebar();
    updateControls();
    if (!quiet) {
      closeSidebarMobile();
      focusComposer();
    }
    return true;
  } catch (error) {
    if (!quiet) {
      showBanner('error', error?.message || 'Could not load chat.', 0);
    }
    return false;
  }
}

function newChat({ keepDraft = false } = {}) {
  if (state.streaming) {
    return;
  }
  state.activeChatId = null;
  state.chat = null;
  state.messages = [];
  state.windowStart = 0;
  state.autoScroll = true;
  state.activeAssistantLocal = null;
  state.pendingStreamMessage = null;
  if (!keepDraft) {
    els.composer.value = '';
    syncComposerRows();
  }
  renderTranscript();
  renderSidebar();
  updateControls();
  closeSidebarMobile();
  focusComposer();
}

async function deleteChat(id) {
  if (state.streaming || !id) {
    return;
  }
  try {
    const response = await fetch(`/api/chats/${encodeURIComponent(id)}`, {
      method: 'DELETE',
      credentials: 'same-origin',
    });
    if (response.status === 401) {
      handleAuthFailure();
      return;
    }
    if (!response.ok && response.status !== 404) {
      throw new Error(await readErrorResponse(response));
    }
    if (state.activeChatId === id) {
      newChat();
    }
    await refreshChats();
  } catch (error) {
    showBanner('error', error?.message || 'Could not delete chat.', 0);
  }
}

async function loadModel(model) {
  if (!model || state.streaming) {
    return;
  }
  const previous = state.activeModel;
  state.banner = null;
  state.modelLoading = true;
  state.modelLoadingName = model;
  updateControls();
  renderModels();
  try {
    const response = await fetch('/api/models/load', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    });
    if (response.status === 401) {
      handleAuthFailure();
      return;
    }
    if (!response.ok) {
      const message = await readErrorResponse(response);
      state.modelLoading = false;
      state.modelLoadingName = null;
      state.activeModel = previous;
      renderModels();
      updateControls();
      showBanner('error', message || 'Model load failed.', 0);
      return;
    }
    const meta = await response.json().catch(() => null);
    if (meta && typeof meta === 'object') {
      state.meta = meta;
      updateReasoningOptions();
    }
    state.settings.last_model = model;
    state.modelLoading = false;
    state.modelLoadingName = null;
    saveSettings().catch(() => {});
    await refreshServer();
    showBanner('success', `Loaded ${model}.`, 3000);
  } catch (error) {
    state.modelLoading = false;
    state.modelLoadingName = null;
    state.activeModel = previous;
    renderModels();
    updateControls();
    showBanner('error', error?.message || 'Model load failed.', 0);
    refreshServer().catch(() => {});
  }
}

async function handleRefresh() {
  if (state.refreshing) {
    return;
  }
  state.refreshing = true;
  state.banner = null;
  updateControls();
  try {
    await Promise.allSettled([refreshSettings(), refreshServer(), refreshChats()]);
    if (state.activeChatId && !state.streaming) {
      await openChat(state.activeChatId, { quiet: true });
    }
  } finally {
    state.refreshing = false;
    updateControls();
  }
}

function restoreDraft(draft) {
  if (!draft) {
    return;
  }
  if (els.composer.value.trim() === '') {
    els.composer.value = draft;
    syncComposerRows();
    updateControls();
  }
}

function startStreaming() {
  state.streaming = true;
  state.autoScroll = true;
  state.banner = null;
  updateControls();
}

function endStreaming(assistant) {
  state.streaming = false;
  state.abortController = null;
  state.stopRequested = false;
  state.activeAssistantLocal = null;
  if (assistant) {
    flushMessageUpdate(assistant);
  }
  updateControls();
  focusComposer();
}

async function consumeSse(response, onEvent) {
  if (!response.body) {
    throw new Error('Streaming response has no body.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let lineBuffer = '';
  let eventName = 'message';
  let dataLines = [];

  const dispatch = () => {
    if (dataLines.length > 0) {
      const data = dataLines.join('\n');
      const name = eventName;
      dataLines = [];
      eventName = 'message';
      onEvent(name, data);
    } else {
      eventName = 'message';
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      lineBuffer += decoder.decode(value, { stream: true });
      let newline = lineBuffer.indexOf('\n');
      while (newline >= 0) {
        let line = lineBuffer.slice(0, newline);
        lineBuffer = lineBuffer.slice(newline + 1);
        if (line.endsWith('\r')) {
          line = line.slice(0, -1);
        }
        if (line === '') {
          dispatch();
        } else if (!line.startsWith(':')) {
          if (line.startsWith('event:')) {
            eventName = line.slice(6).trim() || 'message';
          } else if (line.startsWith('data:')) {
            let dataText = line.slice(5);
            if (dataText.startsWith(' ')) {
              dataText = dataText.slice(1);
            }
            dataLines.push(dataText);
          }
        }
        newline = lineBuffer.indexOf('\n');
      }
    }
    lineBuffer += decoder.decode();
    if (lineBuffer.length > 0) {
      let line = lineBuffer;
      if (line.endsWith('\r')) {
        line = line.slice(0, -1);
      }
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim() || 'message';
      } else if (line.startsWith('data:')) {
        let dataText = line.slice(5);
        if (dataText.startsWith(' ')) {
          dataText = dataText.slice(1);
        }
        dataLines.push(dataText);
      }
    }
    dispatch();
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // The lock may already be released after an abort.
    }
  }
}

async function handleSend() {
  if (state.streaming) {
    return;
  }
  const raw = els.composer.value;
  if (raw.trim() === '/new') {
    els.composer.value = '';
    syncComposerRows();
    newChat({ keepDraft: true });
    return;
  }
  if (raw.trim() === '' || !isModelReady() || state.startup || state.serverLost || state.authFailed) {
    updateControls();
    return;
  }

  const draft = raw;
  const model = state.activeModel || state.meta?.model?.id || null;
  const reasoning = effectiveReasoning();
  clearBanner();
  els.composer.value = '';
  syncComposerRows();

  const userMessage = makeLocalMessage('user', raw);
  const assistant = makeLocalMessage('assistant', '');
  assistant.model = model;
  assistant.reasoning_effort = reasoning;
  assistant.state = 'streaming';
  state.messages.push(userMessage, assistant);
  if (state.messages.length > WINDOW_THRESHOLD) {
    state.windowStart = Math.max(0, state.messages.length - WINDOW_SIZE);
  }
  state.autoScroll = true;
  state.activeAssistantLocal = assistant;
  state.pendingStreamMessage = null;
  renderTranscript();
  startStreaming();

  const controller = new AbortController();
  state.abortController = controller;
  state.stopRequested = false;
  let streamErrorMessage = null;
  let streamInterruptedMessage = null;

  try {
    const response = await fetch('/api/complete', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({
        chat_id: state.activeChatId,
        content: raw,
        model,
        reasoning,
        settings: { model, reasoning },
      }),
      signal: controller.signal,
    });

    if (response.status === 401) {
      handleAuthFailure();
      restoreDraft(draft);
      assistant.state = 'error';
      assistant.error = 'Authentication failed. Reopen the UI from its local bootstrap URL.';
      endStreaming(assistant);
      return;
    }

    if (!response.ok) {
      const message = await readErrorResponse(response);
      const serverChatId = response.headers.get('x-oxide-chat-id');
      assistant.state = 'error';
      assistant.error = message || 'Request failed.';
      restoreDraft(draft);
      showBanner('error', assistant.error, 0);
      endStreaming(assistant);
      if (serverChatId) {
        state.activeChatId = serverChatId;
        await openChat(serverChatId, { quiet: true });
        await refreshChats();
      } else {
        refreshChats().catch(() => {});
      }
      return;
    }

    const headerChatId = response.headers.get('x-oxide-chat-id');
    if (headerChatId) {
      state.activeChatId = headerChatId;
      assistant.chatId = headerChatId;
    }

    await consumeSse(response, (eventName, data) => {
      let payload = null;
      try {
        payload = data ? JSON.parse(data) : null;
      } catch {
        payload = null;
      }
      if (eventName === 'start') {
        if (payload) {
          if (payload.chat_id) {
            state.activeChatId = payload.chat_id;
            assistant.chatId = payload.chat_id;
          }
          if (payload.message_id) {
            assistant.serverId = payload.message_id;
          }
          if (payload.user_message_id) {
            userMessage.serverId = payload.user_message_id;
          }
        }
        refreshChats().catch(() => {});
      } else if (eventName === 'reasoning') {
        const text = payload && typeof payload.text === 'string' ? payload.text : '';
        if (text) {
          assistant.reasoning += text;
          assistant.state = 'streaming';
          scheduleMessageUpdate(assistant);
        }
      } else if (eventName === 'content') {
        const text = payload && typeof payload.text === 'string' ? payload.text : '';
        if (text) {
          assistant.content += text;
          assistant.state = 'streaming';
          scheduleMessageUpdate(assistant);
        }
      } else if (eventName === 'usage') {
        const usage = payload?.usage || payload;
        if (usage) {
          assistant.usage = usage;
          applyUsageMetrics(usage);
        }
      } else if (eventName === 'done') {
        if (payload?.usage) {
          assistant.usage = payload.usage;
          applyUsageMetrics(payload.usage);
        }
        assistant.state = 'complete';
        assistant.error = null;
        flushMessageUpdate(assistant);
      } else if (eventName === 'error') {
        streamErrorMessage = payload?.message || data || 'Generation failed.';
        assistant.state = 'error';
        assistant.error = streamErrorMessage;
        flushMessageUpdate(assistant);
      } else if (eventName === 'interrupted') {
        streamInterruptedMessage = payload?.message || null;
        assistant.state = 'interrupted';
        assistant.error = streamInterruptedMessage;
        flushMessageUpdate(assistant);
      }
    });

    if (assistant.state === 'streaming') {
      assistant.state = 'interrupted';
      assistant.error = 'Stream closed before completion.';
    }
    flushMessageUpdate(assistant);
    endStreaming(assistant);

    if (assistant.state === 'error') {
      restoreDraft(draft);
      showBanner('error', streamErrorMessage || assistant.error || 'Generation failed.', 0);
    } else if (assistant.state === 'interrupted' && !state.stopRequested) {
      showBanner(
        'warning',
        streamInterruptedMessage || assistant.error || 'Reply interrupted.',
        streamInterruptedMessage ? 0 : 4000,
      );
    }
    refreshChats().catch(() => {});
  } catch (error) {
    if (error && error.name === 'AbortError') {
      if (assistant.state === 'streaming') {
        assistant.state = 'interrupted';
        assistant.error = null;
      }
      endStreaming(assistant);
      refreshChats().catch(() => {});
      return;
    }
    const message = error && error.message ? error.message : 'Connection lost.';
    if (assistant.state === 'streaming') {
      assistant.state = 'interrupted';
      assistant.error = message;
    }
    restoreDraft(draft);
    showBanner('error', message, 0);
    endStreaming(assistant);
    refreshChats().catch(() => {});
    refreshServer().catch(() => {});
  }
}

function handleStop() {
  if (!state.streaming) {
    return;
  }
  state.stopRequested = true;
  const assistant = state.activeAssistantLocal;
  const chatId = state.activeChatId || assistant?.chatId;
  if (assistant && assistant.state === 'streaming') {
    assistant.state = 'interrupted';
    assistant.error = null;
    flushMessageUpdate(assistant);
  }
  if (state.abortController) {
    state.abortController.abort();
  } else {
    endStreaming(assistant);
  }
  if (chatId) {
    fetch(`/api/chats/${encodeURIComponent(chatId)}/interrupt`, {
      method: 'POST',
      credentials: 'same-origin',
    }).catch(() => {});
  }
}

async function copyCodeBlock(button) {
  const pre = button.closest('pre');
  const code = pre ? pre.querySelector('code') : null;
  const text = code ? code.textContent : '';
  if (!text) {
    return;
  }
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      throw new Error('Clipboard unavailable');
    }
    button.textContent = 'Copied';
  } catch {
    button.textContent = 'Copy failed';
  }
  window.setTimeout(() => {
    if (button.isConnected) {
      button.textContent = 'Copy';
    }
  }, 1500);
}

function openExternal(url) {
  fetch('/api/open-external', {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
  })
    .then(async (response) => {
      if (!response.ok) {
        const message = await readErrorResponse(response);
        showBanner('warning', message || 'Could not open link.', 4000);
      }
    })
    .catch(() => {
      showBanner('warning', 'Could not open link.', 4000);
    });
}

function bindEvents() {
  els.sidebarToggle.addEventListener('click', toggleSidebar);
  els.newChatButton.addEventListener('click', () => newChat());
  els.refreshButton.addEventListener('click', () => {
    handleRefresh().catch(() => {});
  });
  els.jumpLatest.addEventListener('click', () => {
    state.autoScroll = true;
    els.transcript.scrollTop = els.transcript.scrollHeight;
    updateJumpLatest();
  });

  updateReasoningOptions();
  els.modelSelect.addEventListener('change', () => {
    loadModel(els.modelSelect.value).catch(() => {});
  });
  els.reasoningSelect.addEventListener('change', () => {
    const reasoning = normalizeReasoning(els.reasoningSelect.value) || serverDefaultReasoning();
    state.reasoningTouched = true;
    state.settings.reasoning = reasoning;
    saveSettings().catch(() => {});
    updateControls();
  });

  els.composer.addEventListener('input', () => {
    syncComposerRows();
    updateControls();
  });
  els.composer.addEventListener('compositionstart', () => {
    state.composing = true;
  });
  els.composer.addEventListener('compositionend', () => {
    state.composing = false;
  });
  els.composer.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' || event.shiftKey) {
      return;
    }
    if (state.composing || event.isComposing || event.keyCode === 229) {
      return;
    }
    event.preventDefault();
    handleSend().catch(() => {});
  });
  els.sendButton.addEventListener('click', () => {
    handleSend().catch(() => {});
  });
  els.stopButton.addEventListener('click', handleStop);

  els.transcript.addEventListener('scroll', () => {
    const current = els.transcript.scrollTop;
    const distance = els.transcript.scrollHeight - current - els.transcript.clientHeight;
    if (distance <= 32) {
      state.autoScroll = true;
    } else if (current < state.lastScrollTop - 4 || distance > 80) {
      state.autoScroll = false;
    }
    state.lastScrollTop = current;
    if (current <= 4 && state.windowStart > 0) {
      loadEarlierMessages();
    }
    updateJumpLatest();
  }, { passive: true });

  els.transcript.addEventListener('click', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) {
      return;
    }
    const copyButton = target.closest('button.copy-code');
    if (copyButton) {
      event.preventDefault();
      copyCodeBlock(copyButton).catch(() => {});
      return;
    }
    const anchor = target.closest('a[href]');
    if (anchor) {
      event.preventDefault();
      const raw = anchor.getAttribute('href') || '';
      const colon = raw.indexOf(':');
      const scheme = colon > 0 ? raw.slice(0, colon).toLowerCase() : '';
      if (scheme === 'http' || scheme === 'https') {
        try {
          const parsed = new URL(raw, window.location.origin);
          if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
            openExternal(parsed.href);
          }
        } catch {
          // Unsafe or malformed links are ignored.
        }
      }
    }
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      closeSidebarMobile();
    }
  });
  window.addEventListener('resize', () => {
    if (window.innerWidth > 760) {
      closeSidebarMobile();
    }
  });
  window.addEventListener('pagehide', () => {
    if (state.streaming && state.activeChatId && navigator.sendBeacon) {
      navigator.sendBeacon(`/api/chats/${encodeURIComponent(state.activeChatId)}/interrupt`);
    }
  });
}

async function init() {
  stripBootstrapToken();
  bindEvents();
  state.startup = true;
  updateControls();
  renderTranscript();
  renderSidebar();
  renderModels();
  startPolling();
  await Promise.allSettled([refreshSettings(), refreshServer(), refreshChats()]);
  state.startup = false;
  updateControls();
  if (!state.authFailed && state.chats.length > 0) {
    await openChat(state.chats[0].id, { quiet: true });
  }
  focusComposer();
}

init().catch((error) => {
  state.startup = false;
  showBanner('error', error?.message || 'Startup failed.', 0);
  updateControls();
});
