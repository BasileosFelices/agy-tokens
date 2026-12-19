import {
  App,
  applyDocumentTheme,
  applyHostFonts,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';
import './styles.css';

interface TokenTotals {
  calls: number;
  uncached_input: number;
  cache_read: number;
  total_input: number;
  cache_hit_pct: number;
  output: number;
  total_tokens: number;
}

interface DayRow extends TokenTotals {
  date: string;
  weekday: string;
}

interface ModelRow extends TokenTotals {
  model: string;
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

interface DashboardPayload {
  view: 'dashboard';
  version: string;
  generated_at: string;
  db_path: string;
  filters: {
    days: number;
    project: string;
    model: string;
    rollup: boolean;
    sort_by: 'recent' | 'total' | 'output' | 'uncached';
  };
  sync: {
    transcripts_found: number;
    transcripts_parsed: number;
    transcripts_skipped: number;
    invocations_inserted: number;
    invocations_updated: number;
  } | null;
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
  available_projects: string[];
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

type ActiveTab = 'conversations' | 'projects' | 'models' | 'days';

const state: {
  dashboard: DashboardPayload | null;
  detail: ConversationDetailPayload | null;
  tab: ActiveTab;
  days: number;
  project: string;
  model: string;
  rollup: boolean;
  sortBy: 'recent' | 'total' | 'output' | 'uncached';
  exact: boolean;
  chartMode: 'all' | 'fresh';
  search: string;
  busy: boolean;
  error: string | null;
  activeDayIdx: number | null;
} = {
  dashboard: null,
  detail: null,
  tab: 'conversations',
  days: 14,
  project: '',
  model: '',
  rollup: true,
  sortBy: 'recent',
  exact: false,
  chartMode: 'all',
  search: '',
  busy: false,
  error: null,
  activeDayIdx: null,
};

const rootEl = document.getElementById('root') as HTMLDivElement;
const app = new App({name: 'agy-tokens', version: '0.1.0'}, {});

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

function sumTotals(rows: TokenTotals[]): TokenTotals {
  let calls = 0;
  let uncached = 0;
  let cached = 0;
  let output = 0;
  for (const r of rows) {
    calls += r.calls;
    uncached += r.uncached_input;
    cached += r.cache_read;
    output += r.output;
  }
  const totalIn = uncached + cached;
  return {
    calls,
    uncached_input: uncached,
    cache_read: cached,
    total_input: totalIn,
    cache_hit_pct: totalIn > 0 ? Math.round((cached / totalIn) * 1000) / 10 : 0,
    output,
    total_tokens: totalIn + output,
  };
}

function applyHostContext(ctx: ReturnType<App['getHostContext']>): void {
  if (!ctx) return;
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.css?.fonts) applyHostFonts(ctx.styles.css.fonts);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
}

async function fetchDashboard(syncFirst = false): Promise<void> {
  state.busy = true;
  state.error = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'query_usage',
      arguments: {
        view: 'dashboard',
        days: state.days,
        project: state.project || null,
        model: state.model || null,
        rollup: state.rollup,
        sort_by: state.sortBy,
        sync_first: syncFirst,
      },
    });
    if (res.isError) {
      const msg = res.content?.find((c) => c.type === 'text')?.text ?? 'Query failed.';
      state.error = msg;
    } else if (res.structuredContent) {
      state.dashboard = res.structuredContent as unknown as DashboardPayload;
      state.detail = null;
      state.activeDayIdx = null;
    }
  } catch (err) {
    state.error = err instanceof Error ? err.message : String(err);
  } finally {
    state.busy = false;
    render();
  }
}

async function fetchConversationDetail(convId: string): Promise<void> {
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
    if (res.isError) {
      const msg = res.content?.find((c) => c.type === 'text')?.text ?? 'Failed to load conversation.';
      state.error = msg;
    } else if (res.structuredContent) {
      state.detail = res.structuredContent as unknown as ConversationDetailPayload;
    }
  } catch (err) {
    state.error = err instanceof Error ? err.message : String(err);
  } finally {
    state.busy = false;
    render();
  }
}

function formatDayReadout(day: DayRow): string {
  return [
    `<span class="readout-strong">${esc(day.date)} (${esc(day.weekday)})</span>`,
    `<span>${day.calls.toLocaleString()} calls</span>`,
    `<span><span class="dot uncached"></span> ${fmtTokens(day.uncached_input)} uncached</span>`,
    `<span><span class="dot cached"></span> ${fmtTokens(day.cache_read)} cached (${day.cache_hit_pct.toFixed(1)}%)</span>`,
    `<span><span class="dot output"></span> ${fmtTokens(day.output)} out</span>`,
    `<span class="readout-strong">${fmtTokens(day.total_tokens)} total</span>`,
  ].join('<span class="readout-sep">·</span>');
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

  return `<section class="metric-strip">
    <div class="metric-item">
      <div class="metric-label">Total tokens</div>
      <div class="metric-value">${fmtTokens(t.total_tokens)}</div>
      <div class="metric-sub">${t.calls.toLocaleString()} calls · ${convLabel}</div>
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
  </section>`;
}

function renderTable(data: DashboardPayload): string {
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
        <th class="num">Calls</th>
        <th class="num">Uncached</th>
        <th class="num">Cached</th>
        <th class="num">Cache%</th>
        <th class="num">Output</th>
        <th class="num">Total</th>
      </tr></thead>
      <tbody>${rows
        .map(
          (r) => `<tr class="clickable-row" data-open-conv="${esc(r.conversation_id)}">
        <td class="cell-title" title="${esc(r.title)}">
          ${r.is_subagent ? '<span class="badge">sub</span> ' : ''}${esc(r.title)}${r.subagent_count > 0 ? `<span class="badge">+${r.subagent_count}</span>` : ''}
        </td>
        <td class="cell-project c-dim" title="${esc(r.project_name)}">${esc(r.project_name)}</td>
        <td class="num num-secondary">${r.calls.toLocaleString()}</td>
        <td class="num num-secondary">${fmtTokens(r.uncached_input)}</td>
        <td class="num num-secondary">${fmtTokens(r.cache_read)}</td>
        <td class="num ${cacheClass(r.cache_hit_pct)}">${r.cache_hit_pct.toFixed(1)}%</td>
        <td class="num num-secondary">${fmtTokens(r.output)}</td>
        <td class="num num-primary">${fmtTokens(r.total_tokens)}</td>
      </tr>`,
        )
        .join('')}</tbody>
      <tfoot><tr>
        <td>Total (${rows.length})</td>
        <td></td>
        <td class="num">${tot.calls.toLocaleString()}</td>
        <td class="num">${fmtTokens(tot.uncached_input)}</td>
        <td class="num">${fmtTokens(tot.cache_read)}</td>
        <td class="num ${cacheClass(tot.cache_hit_pct)}">${tot.cache_hit_pct.toFixed(1)}%</td>
        <td class="num">${fmtTokens(tot.output)}</td>
        <td class="num">${fmtTokens(tot.total_tokens)}</td>
      </tr></tfoot>
    </table></div>`;
  }

  if (state.tab === 'projects') {
    const rows = q
      ? data.projects.filter((r) => r.project_name.toLowerCase().includes(q))
      : data.projects;
    if (rows.length === 0) return `<div class="empty-state">No matching projects.</div>`;
    const tot = sumTotals(rows);
    return `<div class="table-wrap"><table>
      <thead><tr>
        <th>Project</th>
        <th class="num">Convs</th>
        <th class="num">Calls</th>
        <th class="num">Uncached</th>
        <th class="num">Cached</th>
        <th class="num">Cache%</th>
        <th class="num">Output</th>
        <th class="num">Total</th>
      </tr></thead>
      <tbody>${rows
        .map(
          (r) => `<tr class="clickable-row" data-filter-project="${esc(r.project_name)}">
        <td class="cell-project">${esc(r.project_name)}</td>
        <td class="num num-secondary">${r.root_conversations}${r.subagents ? `+${r.subagents}` : ''}</td>
        <td class="num num-secondary">${r.calls.toLocaleString()}</td>
        <td class="num num-secondary">${fmtTokens(r.uncached_input)}</td>
        <td class="num num-secondary">${fmtTokens(r.cache_read)}</td>
        <td class="num ${cacheClass(r.cache_hit_pct)}">${r.cache_hit_pct.toFixed(1)}%</td>
        <td class="num num-secondary">${fmtTokens(r.output)}</td>
        <td class="num num-primary">${fmtTokens(r.total_tokens)}</td>
      </tr>`,
        )
        .join('')}</tbody>
      <tfoot><tr>
        <td>Total (${rows.length})</td>
        <td class="num">${rows.reduce((a, r) => a + r.root_conversations, 0)}</td>
        <td class="num">${tot.calls.toLocaleString()}</td>
        <td class="num">${fmtTokens(tot.uncached_input)}</td>
        <td class="num">${fmtTokens(tot.cache_read)}</td>
        <td class="num ${cacheClass(tot.cache_hit_pct)}">${tot.cache_hit_pct.toFixed(1)}%</td>
        <td class="num">${fmtTokens(tot.output)}</td>
        <td class="num">${fmtTokens(tot.total_tokens)}</td>
      </tr></tfoot>
    </table></div>`;
  }

  if (state.tab === 'models') {
    const rows = q ? data.models.filter((r) => r.model.toLowerCase().includes(q)) : data.models;
    if (rows.length === 0) return `<div class="empty-state">No matching models.</div>`;
    const tot = sumTotals(rows);
    const grand = data.summary.totals.total_tokens || 1;
    return `<div class="table-wrap"><table>
      <thead><tr>
        <th>Model</th>
        <th>Share</th>
        <th class="num">Calls</th>
        <th class="num">Uncached</th>
        <th class="num">Cached</th>
        <th class="num">Cache%</th>
        <th class="num">Output</th>
        <th class="num">Total</th>
      </tr></thead>
      <tbody>${rows
        .map((r) => {
          const share = (r.total_tokens / grand) * 100;
          return `<tr class="clickable-row" data-filter-model="${esc(r.model)}">
        <td class="mono">${esc(r.model)}</td>
        <td><span class="share-bar-bg"><span class="share-bar-fill" style="width:${Math.min(100, share).toFixed(1)}%"></span></span><span class="c-dim">${share.toFixed(1)}%</span></td>
        <td class="num num-secondary">${r.calls.toLocaleString()}</td>
        <td class="num num-secondary">${fmtTokens(r.uncached_input)}</td>
        <td class="num num-secondary">${fmtTokens(r.cache_read)}</td>
        <td class="num ${cacheClass(r.cache_hit_pct)}">${r.cache_hit_pct.toFixed(1)}%</td>
        <td class="num num-secondary">${fmtTokens(r.output)}</td>
        <td class="num num-primary">${fmtTokens(r.total_tokens)}</td>
      </tr>`;
        })
        .join('')}</tbody>
      <tfoot><tr>
        <td>Total (${rows.length})</td>
        <td class="c-dim">100%</td>
        <td class="num">${tot.calls.toLocaleString()}</td>
        <td class="num">${fmtTokens(tot.uncached_input)}</td>
        <td class="num">${fmtTokens(tot.cache_read)}</td>
        <td class="num ${cacheClass(tot.cache_hit_pct)}">${tot.cache_hit_pct.toFixed(1)}%</td>
        <td class="num">${fmtTokens(tot.output)}</td>
        <td class="num">${fmtTokens(tot.total_tokens)}</td>
      </tr></tfoot>
    </table></div>`;
  }

  // days tab
  const rows = [...data.days].reverse();
  if (rows.length === 0) return `<div class="empty-state">No daily records in this range.</div>`;
  const tot = sumTotals(rows);
  return `<div class="table-wrap"><table>
    <thead><tr>
      <th>Date</th>
      <th>Day</th>
      <th class="num">Calls</th>
      <th class="num">Uncached</th>
      <th class="num">Cached</th>
      <th class="num">Cache%</th>
      <th class="num">Output</th>
      <th class="num">Total</th>
    </tr></thead>
    <tbody>${rows
      .map(
        (r) => `<tr>
      <td class="mono">${esc(r.date)}</td>
      <td class="c-dim">${esc(r.weekday)}</td>
      <td class="num num-secondary">${r.calls.toLocaleString()}</td>
      <td class="num num-secondary">${fmtTokens(r.uncached_input)}</td>
      <td class="num num-secondary">${fmtTokens(r.cache_read)}</td>
      <td class="num ${cacheClass(r.cache_hit_pct)}">${r.cache_hit_pct.toFixed(1)}%</td>
      <td class="num num-secondary">${fmtTokens(r.output)}</td>
      <td class="num num-primary">${fmtTokens(r.total_tokens)}</td>
    </tr>`,
      )
      .join('')}</tbody>
    <tfoot><tr>
      <td>Total</td>
      <td class="c-dim">${rows.length}d</td>
      <td class="num">${tot.calls.toLocaleString()}</td>
      <td class="num">${fmtTokens(tot.uncached_input)}</td>
      <td class="num">${fmtTokens(tot.cache_read)}</td>
      <td class="num ${cacheClass(tot.cache_hit_pct)}">${tot.cache_hit_pct.toFixed(1)}%</td>
      <td class="num">${fmtTokens(tot.output)}</td>
      <td class="num">${fmtTokens(tot.total_tokens)}</td>
    </tr></tfoot>
  </table></div>`;
}

function renderDetail(d: ConversationDetailPayload): string {
  const subagentsHtml = d.subagents.length
    ? `<section class="sub-section">
        <span class="section-title">Subagents (${d.subagents.length})</span>
        <div class="table-wrap"><table>
          <thead><tr>
            <th>ID</th>
            <th>Subagent</th>
            <th class="num">Calls</th>
            <th class="num">Uncached</th>
            <th class="num">Cached</th>
            <th class="num">Cache%</th>
            <th class="num">Output</th>
            <th class="num">Total</th>
          </tr></thead>
          <tbody>${d.subagents
            .map(
              (s) => `<tr class="clickable-row" data-open-conv="${esc(s.conversation_id)}">
            <td class="mono c-muted">${esc(s.conversation_id.slice(0, 8))}</td>
            <td class="cell-title" title="${esc(s.title)}">${esc(s.title)}</td>
            <td class="num num-secondary">${s.calls.toLocaleString()}</td>
            <td class="num num-secondary">${fmtTokens(s.uncached_input)}</td>
            <td class="num num-secondary">${fmtTokens(s.cache_read)}</td>
            <td class="num ${cacheClass(s.cache_hit_pct)}">${s.cache_hit_pct.toFixed(1)}%</td>
            <td class="num num-secondary">${fmtTokens(s.output)}</td>
            <td class="num num-primary">${fmtTokens(s.total_tokens)}</td>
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
        <button class="btn ${state.exact ? 'active-toggle' : ''}" id="btn-exact">${state.exact ? 'Exact' : 'Compact'}</button>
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
          <th class="num">Calls</th>
          <th class="num">Uncached</th>
          <th class="num">Cached</th>
          <th class="num">Cache%</th>
          <th class="num">Output</th>
          <th class="num">Total</th>
        </tr></thead>
        <tbody>${d.by_model
          .map(
            (m) => `<tr>
          <td class="mono">${esc(m.model)}</td>
          <td class="num num-secondary">${m.calls.toLocaleString()}</td>
          <td class="num num-secondary">${fmtTokens(m.uncached_input)}</td>
          <td class="num num-secondary">${fmtTokens(m.cache_read)}</td>
          <td class="num ${cacheClass(m.cache_hit_pct)}">${m.cache_hit_pct.toFixed(1)}%</td>
          <td class="num num-secondary">${fmtTokens(m.output)}</td>
          <td class="num num-primary">${fmtTokens(m.total_tokens)}</td>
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

  const hasFilters = Boolean(state.project || state.model);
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
          <button class="btn ${state.exact ? 'active-toggle' : ''}" id="btn-exact" title="Toggle exact vs compact numbers">${state.exact ? 'Exact' : 'Compact'}</button>
          <button class="btn" id="btn-sync" ${state.busy ? 'disabled' : ''}>↻ Sync</button>
        </div>
      </div>

      <div class="scope-row">
        <div class="scope-filters">
          <select class="filter-select ${state.project ? 'is-filtered' : ''}" id="sel-project" aria-label="Filter by project">
            <option value="">All projects</option>
            ${data.available_projects
              .map(
                (p) =>
                  `<option value="${esc(p)}" ${state.project === p ? 'selected' : ''}>${esc(p)}</option>`,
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

    ${renderChart(data.days)}

    <section class="table-section">
      <div class="tabs-bar">
        <div class="tabs">
          <button class="tab-btn ${state.tab === 'conversations' ? 'active' : ''}" data-tab="conversations">Conversations<span class="tab-count">${data.conversations.length}</span></button>
          <button class="tab-btn ${state.tab === 'projects' ? 'active' : ''}" data-tab="projects">Projects<span class="tab-count">${data.projects.length}</span></button>
          <button class="tab-btn ${state.tab === 'models' ? 'active' : ''}" data-tab="models">Models<span class="tab-count">${data.models.length}</span></button>
          <button class="tab-btn ${state.tab === 'days' ? 'active' : ''}" data-tab="days">Days<span class="tab-count">${data.days.length}</span></button>
        </div>
        <div class="table-tools">
          ${
            state.tab === 'conversations'
              ? `<select class="filter-select" id="sel-sort" aria-label="Sort conversations">
                  <option value="recent" ${state.sortBy === 'recent' ? 'selected' : ''}>Most recent</option>
                  <option value="total" ${state.sortBy === 'total' ? 'selected' : ''}>Highest total</option>
                  <option value="uncached" ${state.sortBy === 'uncached' ? 'selected' : ''}>Highest uncached</option>
                  <option value="output" ${state.sortBy === 'output' ? 'selected' : ''}>Highest output</option>
                </select>`
              : ''
          }
          ${
            state.tab !== 'days'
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
    state.detail = null;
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

  document.getElementById('btn-exact')?.addEventListener('click', () => {
    state.exact = !state.exact;
    render();
  });

  document.getElementById('btn-sync')?.addEventListener('click', () => {
    void fetchDashboard(true);
  });

  document.getElementById('btn-clear')?.addEventListener('click', () => {
    state.project = '';
    state.model = '';
    void fetchDashboard(false);
  });

  document.getElementById('sel-project')?.addEventListener('change', (ev) => {
    state.project = (ev.target as HTMLSelectElement).value;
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

  for (const el of document.querySelectorAll<HTMLElement>('[data-filter-project]')) {
    el.addEventListener('click', () => {
      const proj = el.dataset.filterProject ?? '';
      state.project = state.project === proj ? '' : proj;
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
    } else {
      const dash = sc as unknown as DashboardPayload;
      state.dashboard = dash;
      state.detail = null;
      state.days = dash.filters.days;
      state.project = dash.filters.project;
      state.model = dash.filters.model;
      state.rollup = dash.filters.rollup;
      state.sortBy = dash.filters.sort_by;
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
