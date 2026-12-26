import {
  App,
  applyDocumentTheme,
  applyHostFonts,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';
import './styles.css';

interface CostFields {
  est_cost_usd?: number | null;
  est_input_cost_usd?: number | null;
  est_cache_cost_usd?: number | null;
  est_output_cost_usd?: number | null;
  est_cost_per_call_usd?: number | null;
  priced_calls?: number;
  unpriced_calls?: number;
}

interface TimingFields {
  model_seconds?: number;
  tool_seconds?: number;
  user_wait_seconds?: number;
  active_seconds?: number;
  timed_calls?: number;
  timed_output_tokens?: number;
  speed_model_seconds?: number;
  speed_output_tokens?: number;
  speed_excluded_heavy_media_calls?: number;
  speed_excluded_short_calls?: number;
  avg_model_seconds?: number | null;
  p50_model_seconds?: number | null;
  p90_model_seconds?: number | null;
  output_tokens_per_sec?: number | null;
}

interface ModelRate {
  model_key: string;
  input_per_1m: number;
  cache_read_per_1m: number;
  output_per_1m: number;
  origin: 'bundled' | 'fetched' | 'override';
}

interface PricingMeta {
  source: string;
  fetched_at: string | null;
  pricing_path: string | null;
  bundled_count: number;
  fetched_count: number;
  override_count: number;
  total_rates: number;
}

interface TokenTotals extends CostFields, TimingFields {
  calls: number;
  uncached_input: number;
  cache_read: number;
  total_input: number;
  cache_hit_pct: number;
  output: number;
  avg_output_per_call?: number | null;
  total_tokens: number;
}

interface DayRow extends TokenTotals {
  date: string;
  weekday: string;
}

interface ModelRow extends TokenTotals {
  model: string;
  rate?: ModelRate | null;
}

interface ProjectRow extends TokenTotals {
  project_id: string;
  project_name: string;
  root_conversations: number;
  subagents: number;
}

interface ConversationRow extends TokenTotals {
  conversation_id: string;
  root_conversation_id: string;
  is_subagent: boolean;
  subagent_count: number;
  project_name: string;
  title: string;
  last_seen_at: string | null;
}

interface QuotaLiveBucket {
  bucket_id: string;
  group_key: 'gemini' | '3p' | null;
  group_name: string;
  bucket_name: string;
  window_type: string;
  models_description: string | null;
  remaining_fraction: number;
  remaining_pct: number;
  used_pct: number;
  reset_time: string | null;
  sampled_at: string;
}

interface QuotaCycleRow extends TokenTotals {
  bucket_id: string;
  group_key: 'gemini' | '3p' | null;
  group_name: string;
  bucket_name: string;
  window_type: string;
  window_start: string;
  reset_time: string;
  first_sampled_at: string;
  last_sampled_at: string;
  first_remaining_fraction: number;
  last_remaining_fraction: number;
  min_remaining_fraction: number;
  exhausted_at: string | null;
  sample_count: number;
  status: 'active' | 'active_exhausted' | 'ended' | 'ended_exhausted' | 'reset_early';
  reset_early?: boolean;
  time_left_seconds: number | null;
  unattributed_calls: number;
  est_unused_usd: number | null;
  est_unused_tokens: number | null;
  implied_capacity_usd: number | null;
}

interface QuotaPollStatus {
  last_attempt_at: string | null;
  last_success_at: string | null;
  last_error: string | null;
  consecutive_failures: number;
}

interface QuotaBurndownPoint {
  sampled_at: string;
  remaining_fraction: number;
}

interface QuotaBurndownPayload {
  bucket_id: string;
  reset_time: string;
  window_start: string | null;
  points: QuotaBurndownPoint[];
}

interface QuotaOverviewPayload {
  live_buckets: QuotaLiveBucket[];
  cycles: QuotaCycleRow[];
  poll_status: QuotaPollStatus;
  active_burndown: QuotaBurndownPayload | null;
  refresh_warning: string | null;
}

interface ProjectOption {
  project_id: string;
  project_name: string;
}

interface DashboardPayload {
  view: 'dashboard';
  version: string;
  generated_at: string;
  db_path: string;
  filters: {
    days: number;
    project_id: string;
    model: string;
    rollup: boolean;
    sort_by: 'recent' | 'total' | 'output' | 'uncached' | 'time';
  };
  sync: {
    transcripts_found: number;
    transcripts_parsed: number;
    transcripts_skipped: number;
    invocations_inserted: number;
    invocations_updated: number;
  } | null;
  pricing?: PricingMeta;
  pricing_updated?: {
    source: string;
    fetched_at: string;
    rates_fetched: number;
    rates_changed: number;
    overrides_preserved: number;
  } | null;
  quota?: QuotaOverviewPayload;
  summary: {
    totals: TokenTotals;
    root_conversations: number;
    subagents: number;
    distinct_models: number;
    distinct_projects: number;
    earliest_at: string | null;
    latest_at: string | null;
  };
  days: DayRow[];
  models: ModelRow[];
  projects: ProjectRow[];
  conversations: ConversationRow[];
  available_projects: ProjectOption[];
  available_models: string[];
}

interface ConversationDetailPayload {
  view: 'conversation';
  conversation_id: string;
  root_conversation_id: string;
  is_subagent: boolean;
  project_id: string;
  project_name: string;
  title: string;
  source_app: string;
  first_seen_at: string | null;
  last_seen_at: string | null;
  rollup_subagents: boolean;
  totals: TokenTotals;
  by_model: ModelRow[];
  by_day: DayRow[];
  subagents: Array<
    {
      conversation_id: string;
      title: string;
      last_seen_at: string | null;
    } & TokenTotals
  >;
}

type ActiveTab = 'conversations' | 'projects' | 'models' | 'days' | 'quota';
type DetailMode = 'tokens' | 'costs' | 'timing' | 'speed';

const QUOTA_STALE_MS = 5 * 60 * 1000;

let dashboardReqSeq = 0;
let detailReqSeq = 0;
let quotaReqSeq = 0;

const state: {
  dashboard: DashboardPayload | null;
  detail: ConversationDetailPayload | null;
  tab: ActiveTab;
  days: number;
  projectId: string;
  model: string;
  rollup: boolean;
  sortBy: 'recent' | 'total' | 'output' | 'uncached' | 'time';
  exact: boolean;
  detailMode: DetailMode;
  chartMode: 'all' | 'fresh';
  search: string;
  busy: boolean;
  pricingBusy: boolean;
  quotaBusy: boolean;
  quotaGroupFilter: 'all' | 'gemini' | '3p';
  selectedCycleKey: string | null;
  burndownCache: Record<string, QuotaBurndownPayload>;
  autoQuotaTriggered: boolean;
  error: string | null;
  activeDayIdx: number | null;
} = {
  dashboard: null,
  detail: null,
  tab: 'conversations',
  days: 14,
  projectId: '',
  model: '',
  rollup: true,
  sortBy: 'recent',
  exact: false,
  detailMode: 'tokens',
  chartMode: 'all',
  search: '',
  busy: false,
  pricingBusy: false,
  quotaBusy: false,
  quotaGroupFilter: 'all',
  selectedCycleKey: null,
  burndownCache: {},
  autoQuotaTriggered: false,
  error: null,
  activeDayIdx: null,
};

declare const __APP_VERSION__: string;

const rootEl = document.getElementById('root') as HTMLDivElement;
const app = new App({name: 'agy-tokens', version: __APP_VERSION__}, {});

function esc(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtTokens(n: number, exact = state.exact): string {
  if (exact) return n.toLocaleString('en-US');
  const abs = Math.abs(n);
  if (abs >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (abs >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function cacheClass(pct: number): string {
  if (pct >= 75) return 'cache-high';
  if (pct >= 40) return 'cache-mid';
  return 'cache-low';
}

function fmtShortDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
  const pad = (x: number) => String(x).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function fmtAxisDate(isoDate: string): string {
  return isoDate.slice(5);
}

function fmtUsd(amount: number): string {
  if (amount === 0) return '$0.00';
  if (Math.abs(amount) < 0.01) return `$${amount.toFixed(4)}`;
  if (Math.abs(amount) >= 1000) return `$${amount.toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;
  return `$${amount.toFixed(2)}`;
}

function fmtUsdPerCallValue(amount: number): string {
  if (amount === 0) return '$0.000';
  if (Math.abs(amount) < 0.01) return `$${amount.toFixed(4)}`;
  if (Math.abs(amount) < 1) return `$${amount.toFixed(3)}`;
  return fmtUsd(amount);
}

function fmtUsdPerCall(row: CostFields): string {
  if (row.est_cost_per_call_usd === null || row.est_cost_per_call_usd === undefined) return '—';
  const partial = (row.unpriced_calls ?? 0) > 0 && (row.priced_calls ?? 0) > 0;
  return `${fmtUsdPerCallValue(row.est_cost_per_call_usd)}${partial ? '*' : ''}`;
}

function fmtCost(row: CostFields, prefix = ''): string {
  if (row.est_cost_usd === null || row.est_cost_usd === undefined) return '—';
  const partial = (row.unpriced_calls ?? 0) > 0 && (row.priced_calls ?? 0) > 0;
  return `${prefix}${fmtUsd(row.est_cost_usd)}${partial ? '*' : ''}`;
}

function fmtCostPart(val: number | null | undefined): string {
  if (val === null || val === undefined) return '—';
  return fmtUsd(val);
}

function costTooltip(row: CostFields): string {
  if (row.est_cost_usd === null || row.est_cost_usd === undefined) {
    return (row.unpriced_calls ?? 0) > 0 ? `${row.unpriced_calls} unpriced call(s)` : 'No pricing data';
  }
  const parts = [
    `In ${fmtUsd(row.est_input_cost_usd ?? 0)}`,
    `Cache ${fmtUsd(row.est_cache_cost_usd ?? 0)}`,
    `Out ${fmtUsd(row.est_output_cost_usd ?? 0)}`,
  ];
  if (row.est_cost_per_call_usd !== null && row.est_cost_per_call_usd !== undefined) {
    parts.push(`${fmtUsdPerCallValue(row.est_cost_per_call_usd)}/call`);
  }
  if ((row.unpriced_calls ?? 0) > 0) {
    parts.push(`${row.unpriced_calls} unpriced excl.`);
  }
  return parts.join(' · ');
}

function fmtRateTriple(rate: ModelRate | null | undefined): string {
  if (!rate) return '—';
  return `${fmtUsd(rate.input_per_1m)} / ${fmtUsd(rate.cache_read_per_1m)} / ${fmtUsd(rate.output_per_1m)}`;
}

function fmtActiveDuration(seconds: number | null | undefined, hasData = true): string {
  if (seconds === null || seconds === undefined || !hasData) return '—';
  const total = Math.max(0, Math.floor(seconds));
  if (total < 60) return `${total}s`;
  if (total < 3600) {
    const mins = Math.floor(total / 60);
    const secs = total % 60;
    return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
  }
  if (total < 86400) {
    const hours = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    return mins > 0 ? `${hours}h ${mins}m` : `${hours}h`;
  }
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  return hours > 0 ? `${days}d ${hours}h` : `${days}d`;
}

function fmtTokPerSec(tps: number | null | undefined): string {
  if (tps === null || tps === undefined || Number.isNaN(tps)) return '—';
  return tps >= 100 ? `${Math.round(tps)}/s` : `${tps.toFixed(1)}/s`;
}

function fmtCallSeconds(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return '—';
  const val = Math.max(0, seconds);
  return val < 60 ? `${val.toFixed(1)}s` : fmtActiveDuration(Math.round(val));
}

function fmtAvgOutPerCall(avgOut: number | null | undefined): string {
  if (avgOut === null || avgOut === undefined || Number.isNaN(avgOut)) return '—';
  return fmtTokens(Math.round(avgOut));
}

function fmtTimedPct(timedCalls: number | undefined, totalCalls: number): string {
  if (!timedCalls || totalCalls <= 0) return '—';
  const pct = Math.min(100, Math.max(0, Math.round((timedCalls / totalCalls) * 100)));
  return `${pct}%`;
}

function timingExclusionSummary(r: TokenTotals): string | null {
  const heavy = r.speed_excluded_heavy_media_calls ?? 0;
  const shortCalls = r.speed_excluded_short_calls ?? 0;
  const parts: string[] = [];
  if (heavy > 0) parts.push(`${heavy.toLocaleString()} heavy-media (video/audio)`);
  if (shortCalls > 0) parts.push(`${shortCalls.toLocaleString()} short (<500 out)`);
  return parts.length > 0 ? `Out/s excludes ${parts.join(' and ')} call(s)` : null;
}

function timingTooltip(r: TokenTotals): string {
  const timed = r.timed_calls ?? 0;
  if (timed <= 0) return 'No timed calls recorded yet';
  const parts = [
    `Model ${fmtActiveDuration(r.model_seconds)}`,
    `Tools ${fmtActiveDuration(r.tool_seconds)}`,
  ];
  if ((r.user_wait_seconds ?? 0) > 0) {
    parts.push(`User wait ${fmtActiveDuration(r.user_wait_seconds)}`);
  }
  if (r.avg_model_seconds !== null && r.avg_model_seconds !== undefined) {
    parts.push(`Avg ${fmtCallSeconds(r.avg_model_seconds)}/call`);
  }
  if (r.p50_model_seconds !== null && r.p50_model_seconds !== undefined) {
    parts.push(`p50 ${fmtCallSeconds(r.p50_model_seconds)}`);
  }
  if (r.p90_model_seconds !== null && r.p90_model_seconds !== undefined) {
    parts.push(`p90 ${fmtCallSeconds(r.p90_model_seconds)}`);
  }
  if (r.output_tokens_per_sec !== null && r.output_tokens_per_sec !== undefined) {
    parts.push(`${fmtTokPerSec(r.output_tokens_per_sec)} out`);
  }
  const excl = timingExclusionSummary(r);
  if (excl) parts.push(excl);
  parts.push(`${timed.toLocaleString()}/${r.calls.toLocaleString()} calls timed`);
  return parts.join(' · ');
}

function renderTimingBar(tot: TokenTotals): string {
  const excl = timingExclusionSummary(tot);
  if (!excl) return '';
  return `<div class="pricing-bar"><span class="c-muted">${esc(excl)}. Totals include all calls.</span></div>`;
}

function renderSpeedBar(tot: TokenTotals): string {
  const notes: string[] = [];
  if ((tot.timed_calls ?? 0) > 0) {
    notes.push('Avg/p50/p90 include all timed calls');
  }
  const excl = timingExclusionSummary(tot);
  if (excl) notes.push(excl);
  const unpriced = tot.unpriced_calls ?? 0;
  if (unpriced > 0) {
    notes.push(`* excludes ${unpriced.toLocaleString()} unpriced call(s)`);
  }
  if (notes.length === 0) return '';
  return `<div class="pricing-bar"><span class="c-muted">${esc(notes.join(' · '))}.</span></div>`;
}

function sumTotals(rows: TokenTotals[], pooled?: TimingFields | null): TokenTotals {
  let calls = 0;
  let uncached = 0;
  let cached = 0;
  let output = 0;
  let inUsd = 0;
  let cacheUsd = 0;
  let outUsd = 0;
  let pricedCalls = 0;
  let unpricedCalls = 0;
  let modelSec = 0;
  let toolSec = 0;
  let waitSec = 0;
  let timedCalls = 0;
  let timedOut = 0;
  let speedModelSec = 0;
  let speedOut = 0;
  let exclHeavy = 0;
  let exclShort = 0;
  for (const r of rows) {
    calls += r.calls;
    uncached += r.uncached_input;
    cached += r.cache_read;
    output += r.output;
    if (r.est_cost_usd !== null && r.est_cost_usd !== undefined) {
      inUsd += r.est_input_cost_usd ?? 0;
      cacheUsd += r.est_cache_cost_usd ?? 0;
      outUsd += r.est_output_cost_usd ?? 0;
      pricedCalls += r.priced_calls ?? r.calls;
      unpricedCalls += r.unpriced_calls ?? 0;
    } else {
      unpricedCalls += r.unpriced_calls ?? r.calls;
    }
    modelSec += r.model_seconds ?? 0;
    toolSec += r.tool_seconds ?? 0;
    waitSec += r.user_wait_seconds ?? 0;
    timedCalls += r.timed_calls ?? 0;
    timedOut += r.timed_output_tokens ?? 0;
    speedModelSec += r.speed_model_seconds ?? r.model_seconds ?? 0;
    speedOut += r.speed_output_tokens ?? r.timed_output_tokens ?? 0;
    exclHeavy += r.speed_excluded_heavy_media_calls ?? 0;
    exclShort += r.speed_excluded_short_calls ?? 0;
  }
  const totalIn = uncached + cached;
  const hasPriced = pricedCalls > 0;
  const totalUsd = inUsd + cacheUsd + outUsd;
  return {
    calls,
    uncached_input: uncached,
    cache_read: cached,
    total_input: totalIn,
    cache_hit_pct: totalIn > 0 ? Math.round((cached / totalIn) * 1000) / 10 : 0,
    output,
    avg_output_per_call: calls > 0 ? Math.round((output / calls) * 10) / 10 : null,
    total_tokens: totalIn + output,
    est_cost_usd: hasPriced ? totalUsd : null,
    est_input_cost_usd: hasPriced ? inUsd : null,
    est_cache_cost_usd: hasPriced ? cacheUsd : null,
    est_output_cost_usd: hasPriced ? outUsd : null,
    est_cost_per_call_usd: hasPriced ? totalUsd / pricedCalls : null,
    priced_calls: pricedCalls,
    unpriced_calls: unpricedCalls,
    model_seconds: modelSec,
    tool_seconds: toolSec,
    user_wait_seconds: waitSec,
    active_seconds: modelSec + toolSec,
    timed_calls: timedCalls,
    timed_output_tokens: timedOut,
    speed_model_seconds: speedModelSec,
    speed_output_tokens: speedOut,
    speed_excluded_heavy_media_calls: exclHeavy,
    speed_excluded_short_calls: exclShort,
    avg_model_seconds: timedCalls > 0 ? Math.round((modelSec / timedCalls) * 10) / 10 : null,
    p50_model_seconds: pooled?.p50_model_seconds ?? null,
    p90_model_seconds: pooled?.p90_model_seconds ?? null,
    output_tokens_per_sec: speedModelSec > 0 ? Math.round((speedOut / speedModelSec) * 10) / 10 : null,
  };
}

function applyHostContext(ctx: ReturnType<App['getHostContext']>): void {
  if (!ctx) return;
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.css?.fonts) applyHostFonts(ctx.styles.css.fonts);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
}

function fmtDurationCompact(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return '—';
  const total = Math.max(0, Math.floor(seconds));
  if (total < 60) return '<1m';
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const mins = Math.floor((total % 3600) / 60);
  if (days > 0) return hours > 0 ? `${days}d ${hours}h` : `${days}d`;
  if (hours > 0) return mins > 0 ? `${hours}h ${mins}m` : `${hours}h`;
  return `${mins}m`;
}

function quotaToneClass(remainingFraction: number): string {
  const pct = remainingFraction * 100;
  if (pct >= 50) return 'quota-ok';
  if (pct >= 20) return 'quota-warn';
  return 'quota-low';
}

function cycleCacheKey(bucketId: string, resetTime: string): string {
  return `${bucketId}::${resetTime}`;
}

function cacheQuotaBurndown(q?: QuotaOverviewPayload): void {
  if (!q?.active_burndown) return;
  const key = cycleCacheKey(q.active_burndown.bucket_id, q.active_burndown.reset_time);
  state.burndownCache[key] = q.active_burndown;
  if (!state.selectedCycleKey) {
    state.selectedCycleKey = key;
  }
}

function maybeAutoRefreshQuota(q?: QuotaOverviewPayload): void {
  if (state.autoQuotaTriggered || !q) return;
  const lastAttempt = q.poll_status.last_attempt_at;
  const isEmpty = q.live_buckets.length === 0;
  const isStale = !lastAttempt || Date.now() - Date.parse(lastAttempt) > QUOTA_STALE_MS;
  if (isEmpty || isStale) {
    state.autoQuotaTriggered = true;
    void fetchQuotaRefresh();
  }
}

async function fetchQuotaRefresh(): Promise<void> {
  if (state.quotaBusy) return;
  const seq = ++dashboardReqSeq;
  const qSeq = ++quotaReqSeq;
  state.quotaBusy = true;
  render();
  try {
    const res = await app.callServerTool({
      name: 'query_usage',
      arguments: {
        view: 'dashboard',
        days: state.days,
        project_id: state.projectId || null,
        model: state.model || null,
        rollup: state.rollup,
        sort_by: state.sortBy,
        sync_first: false,
        refresh_quota: true,
      },
    });
    if (!res.isError && res.structuredContent) {
      const dash = res.structuredContent as unknown as DashboardPayload;
      if (seq === dashboardReqSeq) {
        state.dashboard = dash;
      } else if (state.dashboard && dash.quota) {
        state.dashboard.quota = dash.quota;
      }
      state.burndownCache = {};
      cacheQuotaBurndown(dash.quota);
    } else if (res.isError && qSeq === quotaReqSeq) {
      const msg = res.content?.find((c) => c.type === 'text')?.text ?? 'Quota refresh failed.';
      state.error = msg;
    }
  } catch (err) {
    if (qSeq === quotaReqSeq) {
      state.error = err instanceof Error ? err.message : String(err);
    }
  } finally {
    if (qSeq === quotaReqSeq) {
      state.quotaBusy = false;
      render();
    }
  }
}

async function fetchCycleBurndown(bucketId: string, resetTime: string): Promise<void> {
  const key = cycleCacheKey(bucketId, resetTime);
  state.selectedCycleKey = key;
  if (state.burndownCache[key]) {
    render();
    return;
  }
  render();
  try {
    const res = await app.callServerTool({
      name: 'query_usage',
      arguments: {
        view: 'quota_burndown',
        bucket_id: bucketId,
        reset_time: resetTime,
      },
    });
    if (!res.isError && res.structuredContent) {
      const payload = res.structuredContent as unknown as QuotaBurndownPayload;
      state.burndownCache[key] = payload;
      render();
    }
  } catch {
    // Non-fatal: table still shows all cycle stats even if burndown fails to load.
  }
}

function fmtCountdownForReset(resetTime: string | null): string {
  if (!resetTime) return 'Ready · 100%';
  const diffSec = Math.floor((Date.parse(resetTime) - Date.now()) / 1000);
  if (Number.isNaN(diffSec)) return '—';
  if (diffSec <= 0) return 'reset due';
  return `resets in ${fmtDurationCompact(diffSec)}`;
}

async function fetchDashboard(syncFirst = false, refreshPricing = false, refreshQuota = false): Promise<void> {
  const seq = ++dashboardReqSeq;
  const qSeq = refreshQuota ? ++quotaReqSeq : quotaReqSeq;
  state.busy = true;
  if (refreshPricing) state.pricingBusy = true;
  if (refreshQuota) state.quotaBusy = true;
  state.error = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'query_usage',
      arguments: {
        view: 'dashboard',
        days: state.days,
        project_id: state.projectId || null,
        model: state.model || null,
        rollup: state.rollup,
        sort_by: state.sortBy,
        sync_first: syncFirst,
        refresh_pricing: refreshPricing,
        refresh_quota: refreshQuota,
      },
    });
    if (seq !== dashboardReqSeq) return;
    if (res.isError) {
      const msg = res.content?.find((c) => c.type === 'text')?.text ?? 'Query failed.';
      state.error = msg;
    } else if (res.structuredContent) {
      state.dashboard = res.structuredContent as unknown as DashboardPayload;
      state.detail = null;
      state.activeDayIdx = null;
      cacheQuotaBurndown(state.dashboard.quota);
    }
  } catch (err) {
    if (seq !== dashboardReqSeq) return;
    state.error = err instanceof Error ? err.message : String(err);
  } finally {
    if (seq === dashboardReqSeq) {
      state.busy = false;
      state.pricingBusy = false;
    }
    if (refreshQuota && qSeq === quotaReqSeq) {
      state.quotaBusy = false;
    }
    if (seq === dashboardReqSeq || (refreshQuota && qSeq === quotaReqSeq)) {
      render();
    }
  }
}

async function fetchConversationDetail(convId: string): Promise<void> {
  const seq = ++detailReqSeq;
  state.busy = true;
  state.error = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'query_usage',
      arguments: {
        view: 'conversation',
        conversation_id: convId,
        rollup: state.rollup,
      },
    });
    if (seq !== detailReqSeq) return;
    if (res.isError) {
      const msg = res.content?.find((c) => c.type === 'text')?.text ?? 'Failed to load conversation.';
      state.error = msg;
    } else if (res.structuredContent) {
      state.detail = res.structuredContent as unknown as ConversationDetailPayload;
    }
  } catch (err) {
    if (seq !== detailReqSeq) return;
    state.error = err instanceof Error ? err.message : String(err);
  } finally {
    if (seq === detailReqSeq) {
      state.busy = false;
      render();
    }
  }
}

function formatDayReadout(day: DayRow): string {
  const parts = [
    `<span class="readout-strong">${esc(day.date)} (${esc(day.weekday)})</span>`,
    `<span>${day.calls.toLocaleString()} calls</span>`,
    `<span><span class="dot uncached"></span> ${fmtTokens(day.uncached_input)} uncached</span>`,
    `<span><span class="dot cached"></span> ${fmtTokens(day.cache_read)} cached (${day.cache_hit_pct.toFixed(1)}%)</span>`,
    `<span><span class="dot output"></span> ${fmtTokens(day.output)} out</span>`,
    `<span class="readout-strong">${fmtTokens(day.total_tokens)} total</span>`,
  ];
  if ((day.timed_calls ?? 0) > 0) {
    parts.push(`<span class="c-muted" title="${esc(timingTooltip(day))}">${fmtActiveDuration(day.model_seconds)} model</span>`);
  }
  if (day.est_cost_usd !== null && day.est_cost_usd !== undefined) {
    parts.push(`<span class="c-muted" title="${esc(costTooltip(day))}">${fmtCost(day, '~')}</span>`);
  }
  return parts.join('<span class="readout-sep">·</span>');
}

function renderChart(days: DayRow[]): string {
  if (days.length === 0) {
    return `<section class="chart-section"><div class="empty-state">No daily usage in this range.</div></section>`;
  }

  const freshOnly = state.chartMode === 'fresh';
  const maxVal = Math.max(
    1,
    ...days.map((d) => (freshOnly ? d.uncached_input + d.output : d.total_tokens)),
  );

  // Keep axis labels uncluttered when showing many days
  const maxLabels = 9;
  const labelStep = Math.max(1, Math.ceil(days.length / maxLabels));

  const colsHtml = days
    .map((d, idx) => {
      const totalForMode = freshOnly ? d.uncached_input + d.output : d.total_tokens;
      const barPct = totalForMode > 0 ? Math.max(2, (totalForMode / maxVal) * 100) : 0;

      const outFrac = totalForMode > 0 ? (d.output / totalForMode) * 100 : 0;
      const uncFrac = totalForMode > 0 ? (d.uncached_input / totalForMode) * 100 : 0;
      const cacFrac = freshOnly ? 0 : Math.max(0, 100 - outFrac - uncFrac);

      const segs: string[] = [];
      if (outFrac > 0) segs.push(`<div class="bar-seg output" style="height:${outFrac.toFixed(2)}%"></div>`);
      if (uncFrac > 0) segs.push(`<div class="bar-seg uncached" style="height:${uncFrac.toFixed(2)}%"></div>`);
      if (cacFrac > 0) segs.push(`<div class="bar-seg cached" style="height:${cacFrac.toFixed(2)}%"></div>`);

      const isActive = state.activeDayIdx === idx;
      return `<div class="chart-col ${isActive ? 'is-active' : ''}" data-day-idx="${idx}">
        <div class="bar-stack" style="height:${barPct.toFixed(2)}%">${segs.join('')}</div>
      </div>`;
    })
    .join('');

  const axisHtml = days
    .map((d, idx) => {
      const show = idx % labelStep === 0 || idx === days.length - 1;
      const isActive = state.activeDayIdx === idx;
      return `<div class="axis-tick ${isActive ? 'is-active' : ''}">${show || isActive ? esc(fmtAxisDate(d.date)) : ''}</div>`;
    })
    .join('');

  const activeDay = state.activeDayIdx !== null ? days[state.activeDayIdx] : days[days.length - 1];
  const readoutHtml = activeDay ? formatDayReadout(activeDay) : '';

  return `<section class="chart-section">
    <div class="chart-header">
      <div class="chart-title-group">
        <span class="section-title">Daily usage</span>
        <span class="chart-peak">Peak ${fmtTokens(maxVal)}</span>
      </div>
      <div class="controls-row">
        <div class="legend">
          ${freshOnly ? '' : '<span class="legend-item"><span class="dot cached"></span>Cached</span>'}
          <span class="legend-item"><span class="dot uncached"></span>Uncached</span>
          <span class="legend-item"><span class="dot output"></span>Output</span>
        </div>
        <div class="segmented">
          <button class="seg-btn ${!freshOnly ? 'active' : ''}" data-chart-mode="all">All</button>
          <button class="seg-btn ${freshOnly ? 'active' : ''}" data-chart-mode="fresh">Non-cached</button>
        </div>
      </div>
    </div>
    <div class="chart-canvas">${colsHtml}</div>
    <div class="chart-axis">${axisHtml}</div>
    <div class="chart-readout" id="chart-readout">${readoutHtml}</div>
  </section>`;
}

function renderMetricStrip(
  t: TokenTotals,
  opts: {rootConvs: number; subagents: number},
): string {
  const {rootConvs, subagents} = opts;
  const uncachedShare = t.total_input > 0 ? ((t.uncached_input / t.total_input) * 100).toFixed(1) : '0.0';
  const avgOut = t.calls > 0 ? fmtTokens(Math.round(t.output / t.calls)) : '0';
  const convLabel = `${rootConvs.toLocaleString()} convs${subagents ? ` (+${subagents} sub)` : ''}`;

  const costPill =
    t.est_cost_usd !== null && t.est_cost_usd !== undefined
      ? `<button class="cost-pill" id="btn-cost-pill" type="button" title="${esc(costTooltip(t))}">Est. API ${fmtCost(t, '~')}</button>`
      : '';

  const hasTiming = (t.timed_calls ?? 0) > 0;
  const timeSubParts: string[] = [];
  if (hasTiming) {
    if (t.p50_model_seconds !== null && t.p50_model_seconds !== undefined) {
      timeSubParts.push(`p50 ${fmtCallSeconds(t.p50_model_seconds)}`);
    }
    if (t.p90_model_seconds !== null && t.p90_model_seconds !== undefined) {
      timeSubParts.push(`p90 ${fmtCallSeconds(t.p90_model_seconds)}`);
    }
    if (t.output_tokens_per_sec !== null && t.output_tokens_per_sec !== undefined) {
      timeSubParts.push(fmtTokPerSec(t.output_tokens_per_sec));
    } else {
      timeSubParts.push(`${fmtActiveDuration(t.tool_seconds)} tools`);
    }
  }
  const timeSub = hasTiming ? timeSubParts.join(' · ') : 'No timed calls yet';

  return `<section class="metric-strip">
    <div class="metric-item">
      <div class="metric-label">Total tokens</div>
      <div class="metric-value">${fmtTokens(t.total_tokens)}</div>
      <div class="metric-sub">${t.calls.toLocaleString()} calls · ${convLabel}</div>
      ${costPill}
    </div>
    <div class="metric-item">
      <div class="metric-label"><span class="dot uncached"></span>Uncached input</div>
      <div class="metric-value">${fmtTokens(t.uncached_input)}</div>
      <div class="metric-sub">${uncachedShare}% of ${fmtTokens(t.total_input)} input</div>
    </div>
    <div class="metric-item">
      <div class="metric-label"><span class="dot cached"></span>Cached input</div>
      <div class="metric-value">${fmtTokens(t.cache_read)}</div>
      <div class="metric-sub ${cacheClass(t.cache_hit_pct)}">${t.cache_hit_pct.toFixed(1)}% cache hit</div>
    </div>
    <div class="metric-item">
      <div class="metric-label"><span class="dot output"></span>Output</div>
      <div class="metric-value">${fmtTokens(t.output)}</div>
      <div class="metric-sub">${avgOut} avg / call</div>
    </div>
    <div class="metric-item" title="${esc(timingTooltip(t))}">
      <div class="metric-label">Model time</div>
      <div class="metric-value">${fmtActiveDuration(t.model_seconds, hasTiming)}</div>
      <div class="metric-sub">${esc(timeSub)}</div>
    </div>
  </section>`;
}

function renderDetailModeSegmented(): string {
  const modes: Array<[DetailMode, string, string]> = [
    ['tokens', 'Tokens', 'Show token counts and cache hit rate'],
    ['costs', 'Costs', 'Show detailed API cost breakdown and $/call'],
    ['timing', 'Timing', 'Show model/tool/user-wait time accounting'],
    ['speed', 'Speed', 'Compare per-call latency (p50/p90/avg), out/call, $/call, and Out/s'],
  ];
  return `<div class="segmented" role="group" aria-label="Metric view">${modes
    .map(
      ([mode, label, tip]) =>
        `<button class="seg-btn ${state.detailMode === mode ? 'active' : ''}" data-detail-mode="${mode}" title="${esc(tip)}">${label}</button>`,
    )
    .join('')}</div>`;
}

function metricHeaders(includeRate = false): string {
  if (state.detailMode === 'speed') {
    return `<th class="num">Calls</th><th class="num">Avg/call</th><th class="num">p50/call</th><th class="num">p90/call</th><th class="num">Out/call</th><th class="num">$/call</th><th class="num">Out/s</th><th class="num">Timed</th>`;
  }
  if (state.detailMode === 'timing') {
    return `<th class="num">Calls</th><th class="num">Total</th><th class="num">Model</th><th class="num">Tools</th><th class="num">Wait</th><th class="num">Active</th><th class="num">Out/s</th><th class="num">Timed</th>`;
  }
  if (state.detailMode === 'costs') {
    return `${includeRate ? '<th class="num">Rate / 1M</th>' : ''}<th class="num">Calls</th><th class="num">Total</th><th class="num">In $</th><th class="num">Cache $</th><th class="num">Out $</th><th class="num">$/call</th><th class="num">Est. $</th>`;
  }
  return `<th class="num">Calls</th><th class="num">Uncached</th><th class="num">Cached</th><th class="num">Cache%</th><th class="num">Output</th><th class="num">Total</th><th class="num">Est. $</th>`;
}

function metricCells(r: TokenTotals, rate?: ModelRate | null, includeRate = false): string {
  if (state.detailMode === 'speed') {
    return `<td class="num num-secondary">${r.calls.toLocaleString()}</td><td class="num num-secondary" title="${esc(timingTooltip(r))}">${fmtCallSeconds(r.avg_model_seconds)}</td><td class="num num-primary" title="${esc(timingTooltip(r))}">${fmtCallSeconds(r.p50_model_seconds)}</td><td class="num num-secondary" title="${esc(timingTooltip(r))}">${fmtCallSeconds(r.p90_model_seconds)}</td><td class="num num-secondary">${fmtAvgOutPerCall(r.avg_output_per_call)}</td><td class="num num-cost" title="${esc(costTooltip(r))}">${fmtUsdPerCall(r)}</td><td class="num num-secondary">${fmtTokPerSec(r.output_tokens_per_sec)}</td><td class="num c-muted">${fmtTimedPct(r.timed_calls, r.calls)}</td>`;
  }
  if (state.detailMode === 'timing') {
    const hasTiming = (r.timed_calls ?? 0) > 0;
    return `<td class="num num-secondary">${r.calls.toLocaleString()}</td><td class="num num-secondary">${fmtTokens(r.total_tokens)}</td><td class="num num-primary" title="${esc(timingTooltip(r))}">${fmtActiveDuration(r.model_seconds, hasTiming)}</td><td class="num num-secondary">${fmtActiveDuration(r.tool_seconds, hasTiming)}</td><td class="num num-secondary">${fmtActiveDuration(r.user_wait_seconds, hasTiming)}</td><td class="num num-secondary">${fmtActiveDuration(r.active_seconds, hasTiming)}</td><td class="num num-secondary">${fmtTokPerSec(r.output_tokens_per_sec)}</td><td class="num c-muted">${fmtTimedPct(r.timed_calls, r.calls)}</td>`;
  }
  if (state.detailMode === 'costs') {
    const rateCell = includeRate
      ? `<td class="num c-muted mono" title="${esc(rate ? `${rate.model_key} (${rate.origin})` : 'Unpriced')}">${esc(fmtRateTriple(rate))}</td>`
      : '';
    return `${rateCell}<td class="num num-secondary">${r.calls.toLocaleString()}</td><td class="num num-secondary">${fmtTokens(r.total_tokens)}</td><td class="num num-secondary">${fmtCostPart(r.est_input_cost_usd)}</td><td class="num num-secondary">${fmtCostPart(r.est_cache_cost_usd)}</td><td class="num num-secondary">${fmtCostPart(r.est_output_cost_usd)}</td><td class="num num-cost" title="${esc(costTooltip(r))}">${fmtUsdPerCall(r)}</td><td class="num num-primary" title="${esc(costTooltip(r))}">${fmtCost(r)}</td>`;
  }
  return `<td class="num num-secondary">${r.calls.toLocaleString()}</td><td class="num num-secondary">${fmtTokens(r.uncached_input)}</td><td class="num num-secondary">${fmtTokens(r.cache_read)}</td><td class="num ${cacheClass(r.cache_hit_pct)}">${r.cache_hit_pct.toFixed(1)}%</td><td class="num num-secondary">${fmtTokens(r.output)}</td><td class="num num-primary">${fmtTokens(r.total_tokens)}</td><td class="num num-cost" title="${esc(costTooltip(r))}">${fmtCost(r)}</td>`;
}

function metricFooterCells(tot: TokenTotals, includeRate = false): string {
  if (state.detailMode === 'speed') {
    return `<td class="num">${tot.calls.toLocaleString()}</td><td class="num" title="${esc(timingTooltip(tot))}">${fmtCallSeconds(tot.avg_model_seconds)}</td><td class="num" title="${esc(timingTooltip(tot))}">${fmtCallSeconds(tot.p50_model_seconds)}</td><td class="num" title="${esc(timingTooltip(tot))}">${fmtCallSeconds(tot.p90_model_seconds)}</td><td class="num">${fmtAvgOutPerCall(tot.avg_output_per_call)}</td><td class="num num-cost" title="${esc(costTooltip(tot))}">${fmtUsdPerCall(tot)}</td><td class="num">${fmtTokPerSec(tot.output_tokens_per_sec)}</td><td class="num c-muted">${fmtTimedPct(tot.timed_calls, tot.calls)}</td>`;
  }
  if (state.detailMode === 'timing') {
    const hasTiming = (tot.timed_calls ?? 0) > 0;
    return `<td class="num">${tot.calls.toLocaleString()}</td><td class="num">${fmtTokens(tot.total_tokens)}</td><td class="num" title="${esc(timingTooltip(tot))}">${fmtActiveDuration(tot.model_seconds, hasTiming)}</td><td class="num">${fmtActiveDuration(tot.tool_seconds, hasTiming)}</td><td class="num">${fmtActiveDuration(tot.user_wait_seconds, hasTiming)}</td><td class="num">${fmtActiveDuration(tot.active_seconds, hasTiming)}</td><td class="num">${fmtTokPerSec(tot.output_tokens_per_sec)}</td><td class="num c-muted">${fmtTimedPct(tot.timed_calls, tot.calls)}</td>`;
  }
  if (state.detailMode === 'costs') {
    return `${includeRate ? '<td></td>' : ''}<td class="num">${tot.calls.toLocaleString()}</td><td class="num">${fmtTokens(tot.total_tokens)}</td><td class="num">${fmtCostPart(tot.est_input_cost_usd)}</td><td class="num">${fmtCostPart(tot.est_cache_cost_usd)}</td><td class="num">${fmtCostPart(tot.est_output_cost_usd)}</td><td class="num num-cost" title="${esc(costTooltip(tot))}">${fmtUsdPerCall(tot)}</td><td class="num" title="${esc(costTooltip(tot))}">${fmtCost(tot)}</td>`;
  }
  return `<td class="num">${tot.calls.toLocaleString()}</td><td class="num">${fmtTokens(tot.uncached_input)}</td><td class="num">${fmtTokens(tot.cache_read)}</td><td class="num ${cacheClass(tot.cache_hit_pct)}">${tot.cache_hit_pct.toFixed(1)}%</td><td class="num">${fmtTokens(tot.output)}</td><td class="num">${fmtTokens(tot.total_tokens)}</td><td class="num num-cost" title="${esc(costTooltip(tot))}">${fmtCost(tot)}</td>`;
}

function renderModeFooterBar(data: DashboardPayload, tot: TokenTotals): string {
  if (state.detailMode === 'costs') return renderPricingBar(data, tot.unpriced_calls ?? 0);
  if (state.detailMode === 'timing') return renderTimingBar(tot);
  if (state.detailMode === 'speed') return renderSpeedBar(tot);
  return '';
}

function renderPricingBar(data: DashboardPayload, unpricedCalls: number): string {
  const pm = data.pricing;
  const sourceLabel = pm?.source && pm.source !== 'bundled'
    ? `${pm.source}${pm.fetched_at ? ` · updated ${pm.fetched_at.slice(0, 10)}` : ''}`
    : 'bundled defaults';
  const overrideNote = pm && pm.override_count > 0 ? ` · ${pm.override_count} override(s)` : '';
  const unpricedNote = unpricedCalls > 0 ? ` · * excludes ${unpricedCalls.toLocaleString()} unpriced call(s)` : '';
  const updatedNote = data.pricing_updated
    ? ` · refreshed (${data.pricing_updated.rates_changed} changed)`
    : '';
  return `<div class="pricing-bar">
    <span class="c-muted">Rates: ${esc(sourceLabel)}${esc(overrideNote)}${esc(unpricedNote)}${esc(updatedNote)}</span>
    <button class="btn ghost" id="btn-refresh-pricing" ${state.busy ? 'disabled' : ''}>${state.pricingBusy ? 'Refreshing…' : '↻ Refresh rates'}</button>
  </div>`;
}

function renderQuotaStrip(q?: QuotaOverviewPayload): string {
  if (!q) return '';
  const weekly = q.live_buckets.filter((b) => b.window_type === 'weekly');
  const hasErr = Boolean(q.poll_status.last_error || q.refresh_warning);
  if (weekly.length === 0 && !hasErr) return '';

  const chips = weekly
    .map((b) => {
      const pct = Math.round(b.remaining_fraction * 100);
      const tone = quotaToneClass(b.remaining_fraction);
      const shortGroup = b.group_key === 'gemini' ? 'Gemini' : b.group_key === '3p' ? 'Claude & GPT' : b.group_name;
      return `<button class="quota-chip" type="button" data-open-quota="1" title="Open Quota tab">
        <span class="quota-chip-label">${esc(shortGroup)} Weekly</span>
        <span class="quota-mini-bar"><span class="quota-mini-fill ${tone}" style="width:${Math.max(0, Math.min(100, pct))}%"></span></span>
        <span class="quota-chip-pct ${tone}">${pct}%</span>
        <span class="c-muted">${esc(fmtCountdownForReset(b.reset_time))}</span>
      </button>`;
    })
    .join('');

  const warnPill = hasErr
    ? `<button class="quota-warn-pill" type="button" data-open-quota="1" title="${esc(q.refresh_warning || q.poll_status.last_error || '')}">⚠ Quota poll warning</button>`
    : '';

  return `<div class="quota-strip">${chips}${warnPill}</div>`;
}

function fmtCycleStatusBadge(c: QuotaCycleRow): string {
  const dur = fmtDurationCompact(c.time_left_seconds);
  if (c.status === 'active') return `<span class="quota-status quota-ok">${esc(dur)} left</span>`;
  if (c.status === 'active_exhausted') return `<span class="quota-status quota-low">Hit 0% · ${esc(dur)}</span>`;
  if (c.status === 'reset_early') return `<span class="quota-status c-muted">Reset early</span>`;
  if (c.status === 'ended_exhausted') {
    return c.reset_early
      ? `<span class="quota-status quota-warn">Hit 0% · ${esc(dur)} · Reset early</span>`
      : `<span class="quota-status quota-warn">Hit 0% · ${esc(dur)} early</span>`;
  }
  return `<span class="quota-status c-muted">Ended</span>`;
}

function fmtUnusedSummary(c: QuotaCycleRow): string {
  if (c.est_unused_usd === null && c.est_unused_tokens === null) return '<span class="c-muted">—</span>';
  if (c.last_remaining_fraction <= 0.001) return '<span class="c-muted">$0.00 (0)</span>';
  const parts: string[] = [];
  if (c.est_unused_usd !== null) parts.push(`~${fmtUsd(c.est_unused_usd)}`);
  if (c.est_unused_tokens !== null) parts.push(`<span class="c-muted">(~${fmtTokens(c.est_unused_tokens)})</span>`);
  return parts.join(' ');
}

function renderBurndownChart(cycle: QuotaCycleRow | undefined, bd: QuotaBurndownPayload | undefined): string {
  if (!cycle) return '';
  const startMs = Date.parse(bd?.window_start || cycle.window_start);
  const endMs = Date.parse(cycle.reset_time);
  const spanMs = Math.max(1, endMs - startMs);

  const rawPoints: QuotaBurndownPoint[] =
    bd && bd.points.length > 0
      ? bd.points
      : [
          {sampled_at: cycle.window_start, remaining_fraction: 1},
          {sampled_at: cycle.last_sampled_at, remaining_fraction: cycle.last_remaining_fraction},
        ];

  const W = 680;
  const H = 172;
  const padL = 38;
  const padR = 14;
  const padT = 12;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const toX = (ms: number) => padL + Math.max(0, Math.min(1, (ms - startMs) / spanMs)) * plotW;
  const toY = (frac: number) => padT + (1 - Math.max(0, Math.min(1, frac))) * plotH;

  const pts = rawPoints
    .map((p) => {
      const ms = Date.parse(p.sampled_at);
      return {
        x: toX(ms),
        y: toY(p.remaining_fraction),
        ms,
        sampled_at: p.sampled_at,
        frac: p.remaining_fraction,
      };
    })
    .sort((a, b) => a.ms - b.ms);

  const linePath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
  const lastPt = pts[pts.length - 1];
  const firstPt = pts[0];
  const areaPath =
    pts.length > 1
      ? `${linePath} L${lastPt.x.toFixed(1)},${(padT + plotH).toFixed(1)} L${firstPt.x.toFixed(1)},${(padT + plotH).toFixed(1)} Z`
      : '';

  const nowMs = Date.now();
  const showNow = nowMs >= startMs && nowMs <= endMs;
  const nowX = toX(nowMs);

  const gridLines = [1, 0.75, 0.5, 0.25, 0]
    .map((frac) => {
      const y = toY(frac).toFixed(1);
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" class="bd-grid" />
        <text x="${padL - 6}" y="${Number(y) + 3.5}" text-anchor="end" class="bd-label">${Math.round(frac * 100)}%</text>`;
    })
    .join('');

  const dotCircles = pts
    .map((p, idx) => {
      const pct = (p.frac * 100).toFixed(1);
      const used = ((1 - p.frac) * 100).toFixed(1);
      return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${idx === pts.length - 1 ? 3.5 : 2.5}" class="bd-dot" data-bd-ts="${esc(fmtShortDate(p.sampled_at))}" data-bd-rem="${pct}" data-bd-used="${used}" />`;
    })
    .join('');

  const statusTag =
    cycle.status === 'active' || cycle.status === 'active_exhausted'
      ? 'Active cycle'
      : cycle.status === 'reset_early' || cycle.reset_early
        ? `Reset early ${fmtShortDate(cycle.reset_time)}`
        : `Ended ${fmtShortDate(cycle.reset_time)}`;
  const defaultReadout = `${fmtShortDate(lastPt.sampled_at)} · ${(lastPt.frac * 100).toFixed(1)}% left · ${((1 - lastPt.frac) * 100).toFixed(1)}% used`;

  const durationSec = Math.max(0, Math.round(spanMs / 1000));
  const windowAxisLabel =
    cycle.window_type === '5h' && Math.abs(durationSec - 5 * 3600) <= 300
      ? '5-hour window'
      : cycle.window_type === 'weekly' && Math.abs(durationSec - 7 * 86400) <= 3600
        ? '7-day window'
        : `${fmtDurationCompact(durationSec)} window`;
  const axisSliceEnd = durationSec < 3 * 86400 ? 16 : 10;

  return `<section class="burndown-section">
    <div class="chart-header">
      <div class="chart-title-group">
        <span class="section-title">Burndown · ${esc(cycle.group_name)}</span>
        <span class="chart-peak">${esc(statusTag)}</span>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="bd-swatch-line"></span>Remaining %</span>
        <span class="legend-item"><span class="bd-swatch-pace"></span>Even pace</span>
      </div>
    </div>
    <svg class="burndown-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Quota burndown chart">
      ${gridLines}
      <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT + plotH}" class="bd-pace" />
      ${areaPath ? `<path d="${areaPath}" class="bd-area" />` : ''}
      <path d="${linePath}" class="bd-line" />
      ${showNow ? `<line x1="${nowX.toFixed(1)}" y1="${padT}" x2="${nowX.toFixed(1)}" y2="${padT + plotH}" class="bd-now" /><text x="${nowX.toFixed(1)}" y="${padT + 9}" text-anchor="${nowX > W - 50 ? 'end' : 'start'}" dx="${nowX > W - 50 ? -3 : 3}" class="bd-now-label">Now</text>` : ''}
      ${dotCircles}
      <text x="${padL}" y="${H - 6}" text-anchor="start" class="bd-label">${esc(fmtShortDate(cycle.window_start).slice(5, axisSliceEnd))}</text>
      <text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" class="bd-label">${esc(windowAxisLabel)}</text>
      <text x="${W - padR}" y="${H - 6}" text-anchor="end" class="bd-label">${esc(fmtShortDate(cycle.reset_time).slice(5, axisSliceEnd))}</text>
    </svg>
    <div class="chart-readout" id="bd-readout">${esc(defaultReadout)}</div>
  </section>`;
}

function renderQuotaTab(data: DashboardPayload): string {
  const q = data.quota;
  if (!q) {
    return `<div class="empty-state">Quota tracking unavailable.</div>`;
  }

  const activeWarning = q.refresh_warning || q.poll_status.last_error;
  const warnBanner = activeWarning
    ? `<div class="warning-banner">
        <div>
          <strong>⚠ Quota poll failed</strong>
          ${q.poll_status.last_attempt_at ? `<span class="c-muted"> (${esc(fmtShortDate(q.poll_status.last_attempt_at))}${q.poll_status.consecutive_failures > 1 ? `, ${q.poll_status.consecutive_failures}x` : ''})</span>` : ''}:
          ${esc(activeWarning)}
        </div>
        <button class="btn" id="btn-retry-quota" ${state.quotaBusy ? 'disabled' : ''}>${state.quotaBusy ? 'Retrying…' : '↻ Retry'}</button>
      </div>`
    : '';

  const groupsMap = new Map<string, QuotaLiveBucket[]>();
  for (const b of q.live_buckets) {
    const arr = groupsMap.get(b.group_name) ?? [];
    arr.push(b);
    groupsMap.set(b.group_name, arr);
  }

  const cardsHtml =
    groupsMap.size > 0
      ? `<div class="quota-cards">${Array.from(groupsMap.entries())
          .map(
            ([gName, buckets]) => `<div class="quota-card">
            <div class="quota-card-title">${esc(gName)}</div>
            ${buckets
              .map((b) => {
                const winLabel = b.window_type === 'weekly' ? 'Weekly' : b.window_type === '5h' ? '5-hour' : b.window_type;
                const pct = b.remaining_fraction * 100;
                const tone = quotaToneClass(b.remaining_fraction);
                return `<div class="quota-meter">
                  <div class="quota-meter-head">
                    <span class="quota-meter-name">${esc(winLabel)}</span>
                    <span class="quota-meter-val ${tone}">${pct.toFixed(1)}% left</span>
                  </div>
                  <div class="quota-bar-bg"><div class="quota-bar-fill ${tone}" style="width:${Math.max(0, Math.min(100, pct)).toFixed(1)}%"></div></div>
                  <div class="quota-meter-meta">
                    <span>${b.reset_time ? `Resets ${esc(fmtShortDate(b.reset_time))}` : 'Untouched · full quota'}</span>
                    <span>${esc(fmtCountdownForReset(b.reset_time))}</span>
                  </div>
                </div>`;
              })
              .join('')}
          </div>`,
          )
          .join('')}</div>`
      : `<div class="empty-state">No live quota data cached yet. Click <strong>Refresh quota</strong> to poll <code>agy usage --json</code>.</div>`;

  const filteredCycles =
    state.quotaGroupFilter === 'all'
      ? q.cycles
      : q.cycles.filter((c) => c.group_key === state.quotaGroupFilter);

  const selectedCycle =
    filteredCycles.find((c) => cycleCacheKey(c.bucket_id, c.reset_time) === state.selectedCycleKey) ??
    filteredCycles[0] ??
    q.cycles[0];
  const selectedBd = selectedCycle
    ? state.burndownCache[cycleCacheKey(selectedCycle.bucket_id, selectedCycle.reset_time)]
    : undefined;

  const lastChecked = q.poll_status.last_success_at
    ? `Last checked ${fmtShortDate(q.poll_status.last_success_at)}`
    : 'Not polled yet';

  const cyclesTable =
    filteredCycles.length > 0
      ? `<div class="table-wrap"><table>
          <thead><tr>
            <th>Group</th>
            <th>Ended</th>
            <th>Time Left</th>
            <th class="num">Left</th>
            <th class="num">Tokens</th>
            <th class="num">Est. Cost</th>
            <th class="num">Est. Unused</th>
            <th class="num">Implied 100%</th>
          </tr></thead>
          <tbody>${filteredCycles
            .map((c) => {
              const key = cycleCacheKey(c.bucket_id, c.reset_time);
              const isSelected = selectedCycle && cycleCacheKey(selectedCycle.bucket_id, selectedCycle.reset_time) === key;
              const tone = quotaToneClass(c.last_remaining_fraction);
              return `<tr class="clickable-row ${isSelected ? 'is-selected-row' : ''}" data-cycle-bucket="${esc(c.bucket_id)}" data-cycle-reset="${esc(c.reset_time)}">
                <td>${esc(c.group_name)}</td>
                <td class="mono">${esc(fmtShortDate(c.reset_time))}</td>
                <td>${fmtCycleStatusBadge(c)}</td>
                <td class="num ${tone}">${(c.last_remaining_fraction * 100).toFixed(1)}%</td>
                <td class="num num-primary">${fmtTokens(c.total_tokens)}</td>
                <td class="num num-cost" title="${esc(costTooltip(c))}">${fmtCost(c)}</td>
                <td class="num">${fmtUnusedSummary(c)}</td>
                <td class="num c-muted">${c.implied_capacity_usd !== null ? `~${fmtUsd(c.implied_capacity_usd)}` : '—'}</td>
              </tr>`;
            })
            .join('')}</tbody>
        </table></div>
        <div class="pricing-bar"><span class="c-muted">Unused estimates extrapolate linearly from each cycle's model mix &amp; API cost (≥5% used). Click a row to view its burndown curve.</span></div>`
      : `<div class="empty-state">No recorded weekly cycles match this filter yet.</div>`;

  return `<div class="quota-panel">
    ${warnBanner}
    <div class="quota-panel-head">
      <span class="c-muted">${esc(lastChecked)}</span>
      <button class="btn" id="btn-refresh-quota" ${state.quotaBusy ? 'disabled' : ''}>${state.quotaBusy ? 'Refreshing…' : '↻ Refresh quota'}</button>
    </div>
    ${cardsHtml}
    ${renderBurndownChart(selectedCycle, selectedBd)}
    <div class="sub-section">
      <div class="chart-header">
        <span class="section-title">Weekly Quota Cycles (${filteredCycles.length})</span>
        <div class="segmented">
          <button class="seg-btn ${state.quotaGroupFilter === 'all' ? 'active' : ''}" data-quota-group="all">All</button>
          <button class="seg-btn ${state.quotaGroupFilter === 'gemini' ? 'active' : ''}" data-quota-group="gemini">Gemini</button>
          <button class="seg-btn ${state.quotaGroupFilter === '3p' ? 'active' : ''}" data-quota-group="3p">Claude &amp; GPT</button>
        </div>
      </div>
      ${cyclesTable}
    </div>
  </div>`;
}

function renderTable(data: DashboardPayload): string {
  if (state.tab === 'quota') {
    return renderQuotaTab(data);
  }
  const q = state.search.trim().toLowerCase();

  if (state.tab === 'conversations') {
    const rows = q
      ? data.conversations.filter(
          (r) =>
            r.title.toLowerCase().includes(q) ||
            r.project_name.toLowerCase().includes(q) ||
            r.conversation_id.toLowerCase().includes(q),
        )
      : data.conversations;

    if (rows.length === 0) return `<div class="empty-state">No matching conversations.</div>`;
    const tot = sumTotals(rows);
    return `<div class="table-wrap"><table>
      <thead><tr>
        <th>Conversation</th>
        <th>Project</th>
        ${metricHeaders()}
      </tr></thead>
      <tbody>${rows
        .map(
          (r) => `<tr class="clickable-row" data-open-conv="${esc(r.conversation_id)}">
        <td class="cell-title" title="${esc(r.title)}">
          ${r.is_subagent ? '<span class="badge">sub</span> ' : ''}${esc(r.title)}${r.subagent_count > 0 ? `<span class="badge">+${r.subagent_count}</span>` : ''}
        </td>
        <td class="cell-project c-dim" title="${esc(r.project_name)}">${esc(r.project_name)}</td>
        ${metricCells(r)}
      </tr>`,
        )
        .join('')}</tbody>
      <tfoot><tr>
        <td>Total (${rows.length})</td>
        <td></td>
        ${metricFooterCells(tot)}
      </tr></tfoot>
    </table></div>${renderModeFooterBar(data, tot)}`;
  }

  if (state.tab === 'projects') {
    const rows = q
      ? data.projects.filter((r) => r.project_name.toLowerCase().includes(q))
      : data.projects;
    if (rows.length === 0) return `<div class="empty-state">No matching projects.</div>`;
    const tot = sumTotals(rows, q ? null : data.summary.totals);
    return `<div class="table-wrap"><table>
      <thead><tr>
        <th>Project</th>
        <th class="num">Convs</th>
        ${metricHeaders()}
      </tr></thead>
      <tbody>${rows
        .map(
          (r) => `<tr class="clickable-row" data-filter-project-id="${esc(r.project_id)}">
        <td class="cell-project">${esc(r.project_name)}</td>
        <td class="num num-secondary">${r.root_conversations}${r.subagents ? `+${r.subagents}` : ''}</td>
        ${metricCells(r)}
      </tr>`,
        )
        .join('')}</tbody>
      <tfoot><tr>
        <td>Total (${rows.length})</td>
        <td class="num">${rows.reduce((a, r) => a + r.root_conversations, 0)}</td>
        ${metricFooterCells(tot)}
      </tr></tfoot>
    </table></div>${renderModeFooterBar(data, tot)}`;
  }

  if (state.tab === 'models') {
    const rows = q ? data.models.filter((r) => r.model.toLowerCase().includes(q)) : data.models;
    if (rows.length === 0) return `<div class="empty-state">No matching models.</div>`;
    const tot = sumTotals(rows, q ? null : data.summary.totals);
    const grand = data.summary.totals.total_tokens || 1;
    return `<div class="table-wrap"><table>
      <thead><tr>
        <th>Model</th>
        <th>Share</th>
        ${metricHeaders(true)}
      </tr></thead>
      <tbody>${rows
        .map((r) => {
          const share = (r.total_tokens / grand) * 100;
          return `<tr class="clickable-row" data-filter-model="${esc(r.model)}">
        <td class="mono">${esc(r.model)}</td>
        <td><span class="share-bar-bg"><span class="share-bar-fill" style="width:${Math.min(100, share).toFixed(1)}%"></span></span><span class="c-dim">${share.toFixed(1)}%</span></td>
        ${metricCells(r, r.rate, true)}
      </tr>`;
        })
        .join('')}</tbody>
      <tfoot><tr>
        <td>Total (${rows.length})</td>
        <td class="c-dim">100%</td>
        ${metricFooterCells(tot, true)}
      </tr></tfoot>
    </table></div>${renderModeFooterBar(data, tot)}`;
  }

  // days tab
  const rows = [...data.days].reverse();
  if (rows.length === 0) return `<div class="empty-state">No daily records in this range.</div>`;
  const tot = sumTotals(rows, data.summary.totals);
  return `<div class="table-wrap"><table>
    <thead><tr>
      <th>Date</th>
      <th>Day</th>
      ${metricHeaders()}
    </tr></thead>
    <tbody>${rows
      .map(
        (r) => `<tr>
      <td class="mono">${esc(r.date)}</td>
      <td class="c-dim">${esc(r.weekday)}</td>
      ${metricCells(r)}
    </tr>`,
      )
      .join('')}</tbody>
    <tfoot><tr>
      <td>Total</td>
      <td class="c-dim">${rows.length}d</td>
      ${metricFooterCells(tot)}
    </tr></tfoot>
  </table></div>${renderModeFooterBar(data, tot)}`;
}

function renderDetail(d: ConversationDetailPayload): string {
  const subagentsHtml = d.subagents.length
    ? `<section class="sub-section">
        <span class="section-title">Subagents (${d.subagents.length})</span>
        <div class="table-wrap"><table>
          <thead><tr>
            <th>ID</th>
            <th>Subagent</th>
            ${metricHeaders()}
          </tr></thead>
          <tbody>${d.subagents
            .map(
              (s) => `<tr class="clickable-row" data-open-conv="${esc(s.conversation_id)}">
            <td class="mono c-muted">${esc(s.conversation_id.slice(0, 8))}</td>
            <td class="cell-title" title="${esc(s.title)}">${esc(s.title)}</td>
            ${metricCells(s)}
          </tr>`,
            )
            .join('')}</tbody>
        </table></div>
      </section>`
    : '';

  return `<div class="shell">
    <div class="header-block">
      <div class="topbar">
        <button class="btn ghost" id="btn-back">← All usage</button>
        <div class="controls-row">
          ${renderDetailModeSegmented()}
          <button class="btn ${state.exact ? 'active-toggle' : ''}" id="btn-exact">${state.exact ? 'Exact' : 'Compact'}</button>
        </div>
      </div>
      <div class="detail-meta">
        <h1 class="detail-title">${esc(d.title)}</h1>
        <div class="detail-sub">
          <span>${esc(d.project_name)}</span>
          <span class="c-muted">·</span>
          <span class="mono c-muted">${esc(d.conversation_id)}</span>
          <span class="c-muted">·</span>
          <span>${fmtShortDate(d.first_seen_at)} → ${fmtShortDate(d.last_seen_at)}</span>
        </div>
      </div>
    </div>

    ${state.error ? `<div class="error-banner">${esc(state.error)}</div>` : ''}

    ${renderMetricStrip(d.totals, {rootConvs: 1, subagents: d.subagents.length})}

    <section class="sub-section">
      <span class="section-title">Models used</span>
      <div class="table-wrap"><table>
        <thead><tr>
          <th>Model</th>
          ${metricHeaders(true)}
        </tr></thead>
        <tbody>${d.by_model
          .map(
            (m) => `<tr>
          <td class="mono">${esc(m.model)}</td>
          ${metricCells(m, m.rate, true)}
        </tr>`,
          )
          .join('')}</tbody>
      </table></div>
    </section>

    ${subagentsHtml}
  </div>`;
}

function render(): void {
  if (state.detail) {
    rootEl.innerHTML = renderDetail(state.detail);
    bindDetailEvents();
    return;
  }

  const data = state.dashboard;
  if (!data) {
    rootEl.innerHTML = state.error
      ? `<div class="shell"><div class="error-banner">${esc(state.error)}</div></div>`
      : `<div class="loading-shell">Loading Token Tracker…</div>`;
    return;
  }

  const t = data.summary.totals;
  const ranges: Array<[number, string]> = [
    [1, 'Today'],
    [7, '7d'],
    [14, '14d'],
    [30, '30d'],
    [0, 'All'],
  ];

  const hasFilters = Boolean(state.projectId || state.model);
  const statusNote = state.busy
    ? 'Syncing…'
    : data.sync && data.sync.invocations_inserted > 0
      ? `+${data.sync.invocations_inserted} new`
      : '';

  rootEl.innerHTML = `<div class="shell">
    <header class="header-block">
      <div class="topbar">
        <div class="brand">
          <h1>Token Tracker</h1>
          ${statusNote ? `<span class="status-note">${esc(statusNote)}</span>` : ''}
        </div>
        <div class="controls-row">
          <div class="segmented">
            ${ranges
              .map(
                ([d, label]) =>
                  `<button class="seg-btn ${state.days === d ? 'active' : ''}" data-days="${d}">${label}</button>`,
              )
              .join('')}
          </div>
          ${renderDetailModeSegmented()}
          <button class="btn ${state.exact ? 'active-toggle' : ''}" id="btn-exact" title="Toggle exact vs compact numbers">${state.exact ? 'Exact' : 'Compact'}</button>
          <button class="btn" id="btn-sync" ${state.busy ? 'disabled' : ''}>↻ Sync</button>
        </div>
      </div>

      <div class="scope-row">
        <div class="scope-filters">
          <select class="filter-select ${state.projectId ? 'is-filtered' : ''}" id="sel-project" aria-label="Filter by project">
            <option value="">All projects</option>
            ${data.available_projects
              .map(
                (p) =>
                  `<option value="${esc(p.project_id)}" ${state.projectId === p.project_id ? 'selected' : ''}>${esc(p.project_name)}</option>`,
              )
              .join('')}
          </select>
          <select class="filter-select ${state.model ? 'is-filtered' : ''}" id="sel-model" aria-label="Filter by model">
            <option value="">All models</option>
            ${data.available_models
              .map(
                (m) =>
                  `<option value="${esc(m)}" ${state.model === m ? 'selected' : ''}>${esc(m)}</option>`,
              )
              .join('')}
          </select>
          <label class="toggle-label">
            <input type="checkbox" id="chk-rollup" ${state.rollup ? 'checked' : ''} />
            Roll up subagents
          </label>
          ${hasFilters ? '<button class="btn ghost" id="btn-clear">Reset</button>' : ''}
        </div>
        <span class="scope-meta">${data.summary.distinct_projects} projects · ${data.summary.distinct_models} models</span>
      </div>
    </header>

    ${state.error ? `<div class="error-banner">${esc(state.error)}</div>` : ''}

    ${renderMetricStrip(t, {rootConvs: data.summary.root_conversations, subagents: data.summary.subagents})}

    ${renderQuotaStrip(data.quota)}

    ${renderChart(data.days)}

    <section class="table-section">
      <div class="tabs-bar">
        <div class="tabs">
          <button class="tab-btn ${state.tab === 'conversations' ? 'active' : ''}" data-tab="conversations">Conversations<span class="tab-count">${data.conversations.length}</span></button>
          <button class="tab-btn ${state.tab === 'projects' ? 'active' : ''}" data-tab="projects">Projects<span class="tab-count">${data.projects.length}</span></button>
          <button class="tab-btn ${state.tab === 'models' ? 'active' : ''}" data-tab="models">Models<span class="tab-count">${data.models.length}</span></button>
          <button class="tab-btn ${state.tab === 'days' ? 'active' : ''}" data-tab="days">Days<span class="tab-count">${data.days.length}</span></button>
          <button class="tab-btn ${state.tab === 'quota' ? 'active' : ''}" data-tab="quota">Quota${data.quota?.poll_status.last_error || data.quota?.refresh_warning ? '<span class="tab-warn-dot" title="Quota poll warning">⚠</span>' : `<span class="tab-count">${data.quota?.cycles.length ?? 0}</span>`}</button>
        </div>
        <div class="table-tools">
          ${
            state.tab === 'conversations'
              ? `<select class="filter-select" id="sel-sort" aria-label="Sort conversations">
                  <option value="recent" ${state.sortBy === 'recent' ? 'selected' : ''}>Most recent</option>
                  <option value="total" ${state.sortBy === 'total' ? 'selected' : ''}>Highest total</option>
                  <option value="time" ${state.sortBy === 'time' ? 'selected' : ''}>Most model time</option>
                  <option value="uncached" ${state.sortBy === 'uncached' ? 'selected' : ''}>Highest uncached</option>
                  <option value="output" ${state.sortBy === 'output' ? 'selected' : ''}>Highest output</option>
                </select>`
              : ''
          }
          ${
            state.tab !== 'days' && state.tab !== 'quota'
              ? `<input class="search-input" id="inp-search" type="search" placeholder="Filter…" value="${esc(state.search)}" />`
              : ''
          }
        </div>
      </div>

      ${renderTable(data)}
    </section>
  </div>`;

  bindDashboardEvents(data);
}

function bindDetailEvents(): void {
  document.getElementById('btn-back')?.addEventListener('click', () => {
    detailReqSeq += 1;
    state.detail = null;
    state.busy = false;
    render();
  });
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-detail-mode]')) {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.detailMode as DetailMode | undefined;
      if (mode) {
        state.detailMode = mode;
        render();
      }
    });
  }
  document.getElementById('btn-cost-pill')?.addEventListener('click', () => {
    state.detailMode = state.detailMode === 'costs' ? 'tokens' : 'costs';
    render();
  });
  document.getElementById('btn-exact')?.addEventListener('click', () => {
    state.exact = !state.exact;
    render();
  });
  for (const el of document.querySelectorAll<HTMLElement>('[data-open-conv]')) {
    el.addEventListener('click', () => {
      const cid = el.dataset.openConv;
      if (cid) void fetchConversationDetail(cid);
    });
  }
}

function bindDashboardEvents(data: DashboardPayload): void {
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-days]')) {
    btn.addEventListener('click', () => {
      state.days = Number(btn.dataset.days ?? '14');
      void fetchDashboard(false);
    });
  }

  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-chart-mode]')) {
    btn.addEventListener('click', () => {
      state.chartMode = btn.dataset.chartMode === 'fresh' ? 'fresh' : 'all';
      render();
    });
  }

  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-tab]')) {
    btn.addEventListener('click', () => {
      state.tab = (btn.dataset.tab as ActiveTab) || 'conversations';
      state.search = '';
      render();
    });
  }

  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-detail-mode]')) {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.detailMode as DetailMode | undefined;
      if (mode) {
        state.detailMode = mode;
        render();
      }
    });
  }

  document.getElementById('btn-cost-pill')?.addEventListener('click', () => {
    state.detailMode = state.detailMode === 'costs' ? 'tokens' : 'costs';
    render();
  });

  document.getElementById('btn-refresh-pricing')?.addEventListener('click', () => {
    void fetchDashboard(false, true);
  });

  document.getElementById('btn-refresh-quota')?.addEventListener('click', () => {
    void fetchQuotaRefresh();
  });

  document.getElementById('btn-retry-quota')?.addEventListener('click', () => {
    void fetchQuotaRefresh();
  });

  for (const el of document.querySelectorAll<HTMLElement>('[data-open-quota]')) {
    el.addEventListener('click', () => {
      state.tab = 'quota';
      render();
    });
  }

  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-quota-group]')) {
    btn.addEventListener('click', () => {
      const grp = btn.dataset.quotaGroup;
      state.quotaGroupFilter = grp === 'gemini' || grp === '3p' ? grp : 'all';
      render();
    });
  }

  for (const row of document.querySelectorAll<HTMLElement>('[data-cycle-bucket]')) {
    row.addEventListener('click', () => {
      const bid = row.dataset.cycleBucket;
      const rt = row.dataset.cycleReset;
      if (bid && rt) void fetchCycleBurndown(bid, rt);
    });
  }

  const bdReadout = document.getElementById('bd-readout');
  for (const dot of document.querySelectorAll<SVGCircleElement>('.bd-dot')) {
    dot.addEventListener('mouseenter', () => {
      if (!bdReadout) return;
      bdReadout.textContent = `${dot.dataset.bdTs ?? ''} · ${dot.dataset.bdRem ?? ''}% left · ${dot.dataset.bdUsed ?? ''}% used`;
    });
  }

  document.getElementById('btn-exact')?.addEventListener('click', () => {
    state.exact = !state.exact;
    render();
  });

  document.getElementById('btn-sync')?.addEventListener('click', () => {
    void fetchDashboard(true);
  });

  document.getElementById('btn-clear')?.addEventListener('click', () => {
    state.projectId = '';
    state.model = '';
    void fetchDashboard(false);
  });

  document.getElementById('sel-project')?.addEventListener('change', (ev) => {
    state.projectId = (ev.target as HTMLSelectElement).value;
    void fetchDashboard(false);
  });

  document.getElementById('sel-model')?.addEventListener('change', (ev) => {
    state.model = (ev.target as HTMLSelectElement).value;
    void fetchDashboard(false);
  });

  document.getElementById('sel-sort')?.addEventListener('change', (ev) => {
    state.sortBy = (ev.target as HTMLSelectElement).value as DashboardPayload['filters']['sort_by'];
    void fetchDashboard(false);
  });

  document.getElementById('chk-rollup')?.addEventListener('change', (ev) => {
    state.rollup = (ev.target as HTMLInputElement).checked;
    void fetchDashboard(false);
  });

  const searchEl = document.getElementById('inp-search') as HTMLInputElement | null;
  searchEl?.addEventListener('input', (ev) => {
    const input = ev.target as HTMLInputElement;
    const pos = input.selectionStart ?? input.value.length;
    state.search = input.value;
    render();
    const next = document.getElementById('inp-search') as HTMLInputElement | null;
    if (next) {
      next.focus();
      next.setSelectionRange(pos, pos);
    }
  });

  for (const el of document.querySelectorAll<HTMLElement>('[data-open-conv]')) {
    el.addEventListener('click', () => {
      const cid = el.dataset.openConv;
      if (cid) void fetchConversationDetail(cid);
    });
  }

  for (const el of document.querySelectorAll<HTMLElement>('[data-filter-project-id]')) {
    el.addEventListener('click', () => {
      const pid = el.dataset.filterProjectId ?? '';
      state.projectId = state.projectId === pid ? '' : pid;
      state.tab = 'conversations';
      void fetchDashboard(false);
    });
  }

  for (const el of document.querySelectorAll<HTMLElement>('[data-filter-model]')) {
    el.addEventListener('click', () => {
      const mod = el.dataset.filterModel ?? '';
      state.model = state.model === mod ? '' : mod;
      state.tab = 'conversations';
      void fetchDashboard(false);
    });
  }

  const readoutEl = document.getElementById('chart-readout');
  const cols = document.querySelectorAll<HTMLElement>('[data-day-idx]');
  const ticks = document.querySelectorAll<HTMLElement>('.axis-tick');
  for (const col of cols) {
    col.addEventListener('mouseenter', () => {
      const idx = Number(col.dataset.dayIdx ?? '-1');
      const day = data.days[idx];
      if (!day || !readoutEl) return;
      state.activeDayIdx = idx;
      for (const c of cols) c.classList.toggle('is-active', Number(c.dataset.dayIdx) === idx);
      ticks.forEach((tEl, i) => tEl.classList.toggle('is-active', i === idx));
      readoutEl.innerHTML = formatDayReadout(day);
    });
  }
}

// Register MCP Apps handlers BEFORE calling app.connect() so initial tool payloads aren't missed.
app.ontoolinput = () => {
  state.busy = true;
  render();
};

app.ontoolresult = (result) => {
  state.busy = false;
  if (result.isError) {
    const msg = result.content?.find((c) => c.type === 'text')?.text ?? 'Error loading usage.';
    state.error = msg;
  } else if (result.structuredContent) {
    const sc = result.structuredContent as Record<string, unknown>;
    if (sc.view === 'conversation') {
      state.detail = sc as unknown as ConversationDetailPayload;
    } else if (sc.view === 'quota_burndown') {
      const bd = sc as unknown as QuotaBurndownPayload;
      state.burndownCache[cycleCacheKey(bd.bucket_id, bd.reset_time)] = bd;
    } else if (sc.view === 'dashboard') {
      const dash = sc as unknown as DashboardPayload;
      state.dashboard = dash;
      state.detail = null;
      state.days = dash.filters.days;
      state.projectId = dash.filters.project_id;
      state.model = dash.filters.model;
      state.rollup = dash.filters.rollup;
      state.sortBy = dash.filters.sort_by;
      cacheQuotaBurndown(dash.quota);
      maybeAutoRefreshQuota(dash.quota);
    }
  }
  render();
};

app.onhostcontextchanged = (ctx) => {
  applyHostContext(ctx);
};

async function boot(): Promise<void> {
  try {
    await app.connect();
    applyHostContext(app.getHostContext());
  } catch (err) {
    state.error = err instanceof Error ? err.message : String(err);
    render();
  }
}

void boot();
