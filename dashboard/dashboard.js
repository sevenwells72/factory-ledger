/* === CNS Factory Dashboard === */
(function () {
  'use strict';

  const API_BASE = 'https://fastapi-production-b73a.up.railway.app/dashboard/api';
  // Automatic reads authenticate normally without extending personal-session idle time.
  const BACKGROUND_READ = { headers: { 'X-FL-Background': '1' } };

  // ── State ──
  const state = {
    config: null,
    currentTab: 'operations',
    lastRefresh: null,
    expandedPanels: new Set(JSON.parse(sessionStorage.getItem('expandedPanels') || '[]')),
    calendarMode: 'rolling', // 'rolling' | 'month'
    calendarOffset: 0,       // 0 = current period, -1 = previous, etc.
    productionCalendarDays: [],
    selectedProductionDate: null,
    searchTimeout: null,
    salesOrderInventory: {
      data: null,
      promise: null,
      error: null
    },
    orderLinesCache: {}, // order_id -> full order detail (cached for inline expand)
    supplies: {
      inventory: [],
      inventoryLoaded: false,
      inventoryTab: 'ingredients',
      expandedProductIds: new Set(),
      lotCache: {},
      expectedReceipts: [],
      expectedReceiptsLoaded: false,
      expectedReceiptsError: null,
      requests: [],
      requestsLoaded: false,
      feedbackTimer: null,
      lastFocusedElement: null,
    },
    recentEntries: {
      loaded: false,
      pollTimer: null,
    },
    // Needs Attention strip (IMP-030). `failures` is the set of background
    // refreshes currently in a failed state; `last` caches the newest count
    // each metric could be derived accurately from, so narrowing a tab's own
    // filter degrades the strip to a stale-but-true number rather than to a
    // fabricated zero (NOTIFY-010).
    attention: {
      failures: new Set(),
      last: Object.create(null),
      // When each refresh last loaded everything its count needs, keyed like
      // `failures`. Printed beside a count whose own refresh has failed since.
      asOf: Object.create(null),
      // Loads whose count is old because of a failure. Outlives `failures` when
      // the next good load was narrowed and could not refresh the count.
      stale: new Set(),
    },
  };

  // ── Commit-in-flight state (IMP-004) ──
  // ACTION-002 / FEEDBACK-001: a commit control must show that the tap
  // registered and must not accept a second tap while the first request is
  // still open. Mirrors the pattern already used by submitSupplyRequest.
  function beginSubmit(btn, busyLabel) {
    if (!btn) return null;
    const prev = { text: btn.textContent, disabled: btn.disabled };
    btn.disabled = true;
    btn.classList.add('is-submitting');
    if (busyLabel) btn.textContent = busyLabel;
    return prev;
  }

  function endSubmit(btn, prev) {
    if (!btn || !prev) return;
    btn.classList.remove('is-submitting');
    if (btn.isConnected) {
      btn.textContent = prev.text;
      btn.disabled = prev.disabled;
    }
  }

  // A checkbox has no label to change, so freeze the row it lives in.
  function beginRowCommit(el) {
    const row = el && el.closest ? (el.closest('.note-card') || el.closest('tr') || el.parentElement) : null;
    if (el) el.disabled = true;
    if (row) row.classList.add('is-committing');
    return { el, row };
  }

  function endRowCommit(handle) {
    if (!handle) return;
    if (handle.el && handle.el.isConnected) handle.el.disabled = false;
    if (handle.row && handle.row.isConnected) handle.row.classList.remove('is-committing');
  }

  // ── Numeric input (IMP-006) ──
  // parseFloat silently truncates: "12O" (letter O) yields 12 and "2,000 lb"
  // pasted from a supplier email yields 2. Every quantity a user types goes
  // through here instead, and anything that is not a complete, finite number
  // is rejected rather than coerced.
  function readNumericInput(el) {
    if (!el) return { empty: true, valid: false, value: null };
    const raw = String(el.value == null ? '' : el.value).trim();
    if (raw === '') return { empty: true, valid: false, value: null };
    // A type="number" field already reports "" for text the browser rejected,
    // but the field can be re-typed or the attribute removed, so re-check.
    if (!/^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/.test(raw)) {
      return { empty: false, valid: false, value: null };
    }
    const value = Number(raw);
    if (!Number.isFinite(value)) return { empty: false, valid: false, value: null };
    return { empty: false, valid: true, value };
  }

  // ── Sticky stack offsets (IMP-002) ──
  // .site-nav is fixed and .app-header/.tab-bar are sticky beneath it. The
  // offsets used to be hard-coded (48px / 91px), which held only for a
  // single-row desktop header; at <=768px the header wraps to three rows and
  // the tab bar landed on top of it, hiding global search and Refresh. The
  // same happened at 200% zoom, which reports a sub-768px viewport. Measure
  // both bars instead and publish their heights as CSS variables.
  function initStickyOffsets() {
    const root = document.documentElement;
    const siteNav = document.querySelector('.site-nav');
    const header = document.querySelector('.app-header');

    function publish() {
      if (siteNav) {
        root.style.setProperty('--site-nav-h', Math.ceil(siteNav.getBoundingClientRect().height) + 'px');
      }
      if (header) {
        root.style.setProperty('--header-h', Math.ceil(header.getBoundingClientRect().height) + 'px');
      }
    }

    publish();

    if (typeof ResizeObserver === 'function') {
      const ro = new ResizeObserver(publish);
      if (siteNav) ro.observe(siteNav);
      if (header) ro.observe(header);
    } else {
      // Older browsers: the CSS defaults stand until something resizes.
      window.addEventListener('resize', publish);
      window.addEventListener('orientationchange', publish);
    }

    // The nav toggle expands .site-nav; ResizeObserver catches it, but fire
    // once directly so the no-ResizeObserver path stays correct too.
    const navToggle = document.getElementById('navToggle');
    if (navToggle) navToggle.addEventListener('click', () => setTimeout(publish, 0));
  }

  // ── Theme ──
  function initTheme() {
    const saved = localStorage.getItem('dashboard-theme');
    const theme = saved || 'dark';
    document.documentElement.setAttribute('data-theme', theme);
    updateThemeIcon(theme);
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'dark';
    const next = current === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('dashboard-theme', next);
    updateThemeIcon(next);
  }

  function updateThemeIcon(theme) {
    const btn = document.getElementById('theme-toggle');
    if (btn) {btn.innerHTML=FLDesign.icon(theme==='dark'?'sun':'moon');btn.setAttribute('aria-label',theme==='dark'?'Switch to light appearance':'Switch to dark appearance');}
  }

  // ── Helpers ──
  function fmt(n) {
    if (n == null) return '—';
    return Number(n).toLocaleString('en-US', { maximumFractionDigits: 1 });
  }

  function fmtInt(n) {
    if (n == null) return '—';
    return Math.floor(Number(n)).toLocaleString('en-US');
  }

  function fmtWt(n) {
    if (n == null) return '—';
    const v = Number(n);
    return Number.isInteger(v) ? v.toLocaleString('en-US') : v.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 2 });
  }

  /**
   * Universal dual-display formatter.
   * @param {number} lbs - weight in pounds
   * @param {number|null} caseSizeLb - case_size_lb (packaged/FG) or default_batch_lb (batch)
   * @param {string} productType - 'finished'|'batch'|'service'|'ingredient'
   * @returns {string} formatted display string
   */
  function fmtQty(lbs, caseSizeLb, productType) {
    if (lbs == null) return '\u2014';
    const v = Number(lbs);
    if (productType === 'service') {
      return Number.isInteger(v) ? v.toLocaleString('en-US') + ' units' : v.toLocaleString('en-US', { maximumFractionDigits: 1 }) + ' units';
    }
    if (productType === 'ingredient' || !caseSizeLb || Number(caseSizeLb) <= 0) {
      return fmtWt(v) + ' lb';
    }
    const cs = Number(caseSizeLb);
    const units = Math.floor(v / cs);
    const lbStr = fmtWt(v);
    if (productType === 'batch') {
      return lbStr + ' lb \u00b7 ' + units.toLocaleString('en-US') + ' batches';
    }
    return lbStr + ' lb \u00b7 ' + units.toLocaleString('en-US') + ' units';
  }

  function inventoryUnitCount(lbs, caseWeightLb) {
    if (lbs == null || !caseWeightLb || Number(caseWeightLb) <= 0) return null;
    return Math.floor(Number(lbs) / Number(caseWeightLb));
  }

  const CASES_PER_PALLET_BY_CASE_SIZE_LB = {
    10: 140,
    25: 60
  };

  const {
    calculateLinePallets,
    calculateOrderPallets
  } = window.PalletCalculations;

  function normalizeCaseSizeLb(value) {
    if (value == null || value === '') return null;
    const n = Number(value);
    if (!Number.isFinite(n)) return null;
    return Number.isInteger(n) ? n : null;
  }

  function palletsForCases(caseSizeLb, cases, casesPerPalletOverride) {
    if (cases == null) return null;
    const casesPerPallet = casesPerPalletOverride
      || CASES_PER_PALLET_BY_CASE_SIZE_LB[normalizeCaseSizeLb(caseSizeLb)];
    if (!casesPerPallet) return null;
    const caseCount = Number(cases);
    if (!Number.isFinite(caseCount)) return null;
    if (caseCount <= 0) return 0;
    return Math.ceil(caseCount / casesPerPallet);
  }

  function parseCaseSizeLbFromText(text) {
    if (!text) return null;
    const match = String(text).match(/\b(10|25)\s*LB\b/i);
    return match ? Number(match[1]) : null;
  }

  function getProductCategory(product) {
    const explicitCategory = String(product?.category || product?.family || '').trim().toLowerCase();
    if (explicitCategory.includes('coconut')) return 'coconut';
    if (explicitCategory.includes('granola')) return 'granola';
    if (explicitCategory.includes('graham')) return 'graham';

    const productName = String(product?.product_name || product?.name || '').trim();
    const normalizedName = productName.replace(/^Batch\s+/i, '');
    if (/coconut/i.test(normalizedName)) return 'coconut';
    if (/granola/i.test(normalizedName) || /^(CQ|SS)\b/i.test(normalizedName)) return 'granola';
    if (/graham/i.test(normalizedName)) return 'graham';
    console.warn('Production calendar product categorized as OTHER:', product);
    return 'other';
  }

  function productionBatchCount(batch) {
    if (batch.batch_count != null) return Number(batch.batch_count);
    if (batch.made_unit_size_lbs) return Number(batch.total_lbs) / Number(batch.made_unit_size_lbs);
    if (batch.standard_batch_size_lbs) return Number(batch.total_lbs) / Number(batch.standard_batch_size_lbs);
    return null;
  }

  function productionUnitCount(finishedGood) {
    if (finishedGood.unit_count != null) return Number(finishedGood.unit_count);
    if (finishedGood.case_size_lb) return Math.floor(Number(finishedGood.total_lbs) / Number(finishedGood.case_size_lb));
    return null;
  }

  const MADE_CATEGORY_DEFS = [
    { key: 'coconut', family: 'coconut', label: 'Coconut pans', singular: 'pan', plural: 'pans' },
    { key: 'granola', family: 'granola', label: 'Granola batches', singular: 'batch', plural: 'batches' },
    { key: 'graham', family: 'graham', label: 'Graham batches', singular: 'batch', plural: 'batches' }
  ];

  const PACKED_CATEGORY_DEFS = [
    { key: 'granola-10lb', family: 'granola', label: 'Granola 10 lb' },
    { key: 'granola-25lb', family: 'granola', label: 'Granola 25 lb' },
    { key: 'granola-bagged', family: 'granola', label: 'Granola bagged' },
    { key: 'coconut', family: 'coconut', label: 'Coconut' },
    { key: 'graham', family: 'graham', label: 'Graham' }
  ];

  const PRODUCTION_FAMILY_DEFS = [
    {
      key: 'coconut', label: 'Coconut', madeKey: 'coconut', madeLabel: 'Made · pans',
      packed: [{ key: 'coconut', detailLabel: 'Packed · labels' }]
    },
    {
      key: 'granola', label: 'Granola', madeKey: 'granola', madeLabel: 'Made · batches',
      packed: [
        { key: 'granola-10lb', detailLabel: 'Packed · 10 lb' },
        { key: 'granola-25lb', detailLabel: 'Packed · 25 lb' },
        { key: 'granola-bagged', detailLabel: 'Packed · bagged' }
      ]
    },
    {
      key: 'graham', label: 'Graham', madeKey: 'graham', madeLabel: 'Made · batches',
      packed: [{ key: 'graham', detailLabel: 'Packed · labels' }]
    }
  ];

  function formatProductionCount(count) {
    if (count == null || !Number.isFinite(Number(count))) return '';
    const numeric = Number(count);
    return Number.isInteger(numeric) ? fmtInt(numeric) : numeric.toFixed(1);
  }

  function formatProductionUnit(count, singular, plural) {
    const formatted = formatProductionCount(count);
    if (!formatted) return '';
    return `${formatted} ${Number(count) === 1 ? singular : plural}`;
  }

  // ── Today So Far (FR-10) ──
  function todayTileCount(value) {
    const count = Number(value);
    if (!Number.isFinite(count)) return '—';
    return Number.isInteger(count) ? fmtInt(count) : count.toFixed(1);
  }

  function todayTileOtherLabel(items) {
    const names = (items || []).map(item => item.product_name).filter(Boolean);
    return names.length ? `Other · ${names.join(', ')}` : 'Other';
  }

  function todayTileUnavailableDetail(items) {
    return (items || []).filter(item => item.count_available === false).map(item => {
      const pounds = Number(item.output_lb);
      return Number.isFinite(pounds) ? `${item.product_name} (${todayTileCount(pounds)} lb)` : item.product_name;
    }).filter(Boolean).join(', ');
  }

  function renderTodayTile(data) {
    const container = document.getElementById('today-tile');
    const dateLabel = document.getElementById('today-tile-date');
    const made = data.made || {};
    const packed = data.packed || {};
    dateLabel.textContent = data.date ? `Plant date: ${FLDesign.date(data.date)} · ET` : 'Plant date unavailable';

    const madeRows = [
      { label: 'Granola', count: made.granola_batches, unit: 'batches', family: 'granola' },
      { label: 'Coconut', count: made.coconut_pans, unit: 'pans', family: 'coconut' },
    ];
    if (Number(made.graham_batches) > 0) {
      madeRows.push({ label: 'Graham', count: made.graham_batches, unit: 'batches', family: 'graham' });
    }
    if (Number(made.other_batches) > 0 || (made.other_products || []).length) {
      madeRows.push({
        label: todayTileOtherLabel(made.other_products), count: made.other_batches,
        unit: 'batches', family: 'other',
        countUnavailable: (made.other_products || []).some(item => item.count_available === false),
        unavailableDetail: todayTileUnavailableDetail(made.other_products),
      });
    }

    const packedRows = [
      { label: 'Granola bulk 10 lb', count: packed.granola_bulk_10lb_cases, unit: 'cases', family: 'granola' },
      { label: 'Granola bulk 25 lb', count: packed.granola_bulk_25lb_cases, unit: 'cases', family: 'granola' },
      { label: 'Granola retail', count: packed.granola_retail_cases, unit: 'cases', family: 'granola', fallback: true },
      { label: 'Coconut', count: packed.coconut_cases, unit: 'cases', family: 'coconut' },
      { label: 'Graham', count: packed.graham_cases, unit: 'cases', family: 'graham' },
    ].filter(row => Number(row.count) > 0);
    if (Number(packed.other_cases) > 0 || (packed.other_products || []).length) {
      packedRows.push({
        label: todayTileOtherLabel(packed.other_products), count: packed.other_cases,
        unit: 'cases', family: 'other',
        countUnavailable: (packed.other_products || []).some(item => item.count_available === false),
        unavailableDetail: todayTileUnavailableDetail(packed.other_products),
      });
    }

    const rowHtml = row => `<div class="today-tile-row family-${escAttr(row.family)}">
      <span>${escHtml(row.label)}${row.fallback ? '<span class="today-tile-limitation" title="The ledger does not yet provide a retail bag/unit count."> · bag count unavailable</span>' : ''}</span>
      <strong>${row.countUnavailable ? `${Number(row.count) > 0 ? `${escHtml(todayTileCount(row.count))} ${escHtml(row.unit)} · ` : ''}count unavailable` : `${escHtml(todayTileCount(row.count))} ${escHtml(row.unit)}`}</strong>
      ${row.countUnavailable && row.unavailableDetail ? `<span class="today-tile-unavailable-detail">${escHtml(row.unavailableDetail)}</span>` : ''}
    </div>`;
    container.innerHTML = `<div class="today-tile-card"><h3>Made</h3>${madeRows.map(rowHtml).join('')}</div>
      <div class="today-tile-card"><h3>Packed</h3>${packedRows.length ? packedRows.map(rowHtml).join('') : '<p class="today-tile-zero">No packing posted yet today.</p>'}</div>`;
  }

  async function refreshTodayTile({ headers } = {}) {
    const latest = beginLoad('today-tile');
    const container = document.getElementById('today-tile');
    const dateLabel = document.getElementById('today-tile-date');
    container.innerHTML = '<div class="today-tile-state loading-indicator">Loading today’s production…</div>';
    dateLabel.textContent = 'Loading plant date…';
    try {
      const data = await fetchSalesAPI('/production/today-tile', { headers });
      if (!latest()) return;
      markRefreshed('today-tile');
      renderTodayTile(data);
    } catch (e) {
      if (!latest()) return;
      setRefreshFailed('today-tile', true);
      dateLabel.textContent = 'Plant date unavailable';
      container.innerHTML = `<div class="today-tile-state today-tile-error">${e.accessUnavailable?'':'<strong>Today’s production could not be loaded.</strong>'}<span>${escHtml(e.message)}</span><button type="button" class="btn-sm today-tile-retry">Retry</button></div>`;
      container.querySelector('.today-tile-retry').addEventListener('click', refreshTodayTile);
    }
  }

  function buildProductionDaySummary(day) {
    const madeByKey = Object.fromEntries(MADE_CATEGORY_DEFS.map(def => [
      def.key,
      { ...def, count: 0, items: [] }
    ]));
    const packedByKey = Object.fromEntries(PACKED_CATEGORY_DEFS.map(def => [
      def.key,
      { ...def, count: 0, items: [] }
    ]));

    for (const batch of (day.batches || [])) {
      const category = getProductCategory(batch);
      const group = madeByKey[category];
      const count = productionBatchCount(batch);
      if (!group || count == null || !Number.isFinite(count) || count <= 0) {
        console.warn('Production calendar made row omitted from classified counts:', batch);
        continue;
      }
      group.count += count;
      group.items.push({
        productId: batch.product_id,
        name: String(batch.product_name || '').trim(),
        count
      });
    }

    for (const finishedGood of (day.finished_goods || [])) {
      const category = getProductCategory(finishedGood);
      let packedKey = null;
      if (category === 'granola' && ['10lb', '25lb', 'bagged'].includes(finishedGood.pack_format)) {
        packedKey = `granola-${finishedGood.pack_format}`;
      } else if (category === 'coconut' || category === 'graham') {
        packedKey = category;
      }

      const group = packedByKey[packedKey];
      const cases = productionUnitCount(finishedGood);
      if (!group || cases == null || !Number.isFinite(cases) || cases <= 0) {
        console.warn('Production calendar packed row omitted from classified case counts:', finishedGood);
        continue;
      }
      group.count += cases;
      group.items.push({
        productId: finishedGood.product_id,
        sku: String(finishedGood.sku || '').trim(),
        name: String(finishedGood.product_name || '').trim(),
        cases
      });
    }

    const made = MADE_CATEGORY_DEFS.map(def => madeByKey[def.key]).filter(group => group.count > 0);
    const packed = PACKED_CATEGORY_DEFS.map(def => packedByKey[def.key]).filter(group => group.count > 0);
    const families = PRODUCTION_FAMILY_DEFS.map(def => {
      const madeGroup = madeByKey[def.madeKey];
      return {
        key: def.key,
        label: def.label,
        made: madeGroup.count > 0 ? { ...madeGroup, detailLabel: def.madeLabel } : null,
        packed: def.packed.map(packedDef => {
          const packedGroup = packedByKey[packedDef.key];
          return packedGroup.count > 0
            ? { ...packedGroup, detailLabel: packedDef.detailLabel }
            : null;
        }).filter(Boolean)
      };
    }).filter(family => family.made || family.packed.length > 0);
    return {
      made,
      packed,
      families,
      hasProduction: families.length > 0
    };
  }

  function getSalesOrderLineCaseSizeLb(line) {
    const fieldCaseSize = normalizeCaseSizeLb(line.case_weight_lb)
      || normalizeCaseSizeLb(line.case_size_lb)
      || normalizeCaseSizeLb(line.default_case_weight_lb);
    if (fieldCaseSize) return fieldCaseSize;
    return parseCaseSizeLbFromText([
      line.product,
      line.product_name,
      line.name,
      line.sku,
      line.odoo_code
    ].filter(Boolean).join(' '));
  }

  function salesOrderLinePallets(line, cases) {
    if (!line || line.is_non_weight || cases == null) return null;
    const caseSizeLb = getSalesOrderLineCaseSizeLb(line);
    return palletsForCases(caseSizeLb, cases);
  }

  function caseBadgeClass(cases) {
    if (cases >= 100) return 'stock-healthy';
    if (cases >= 20) return 'stock-low';
    return 'stock-critical';
  }

  // Cases per pallet, keyed by the finished-goods panel's stable id (the `id`
  // field in dashboard_config.json → finished_goods_panels). Keyed on the panel
  // id rather than case weight so fractional retail case weights (e.g. 7.5 lb,
  // 2.63 lb) never need fragile float matching. Extend as needed.
  const CASES_PER_PALLET = {
    cases_10lb: 140,  // 10 LB Cases
    bulk_25lb: 60,    // 25 LB Bulk Cases
    retail_ss: 115,   // 12x10 OZ Retail Cases (SS Line)
    retail_bs: 144,   // 6x7 OZ Retail Cases (BS Line)
    // retail_bs_8oz (6x8 OZ Retail Cases) intentionally omitted → renders "—"
  };

  function fmtPallets(cases, panelId, caseWeightLb) {
    if (cases == null) return '—';
    const perPallet = CASES_PER_PALLET[panelId]
      || CASES_PER_PALLET_BY_CASE_SIZE_LB[normalizeCaseSizeLb(caseWeightLb)];
    if (!perPallet) return '—';
    return (cases / perPallet).toFixed(1);
  }

  function escHtml(s) {
    if (!s) return '';
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
  }

  function escAttr(s) {
    return escHtml(s).replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function createdAtMeta(record) {
    if (!record || !record.created_date || !record.created_time) return '';
    const source = record.created_at_source || 'unknown';
    let provenance = '';
    if (record.entry_backfilled === true) provenance = ' · backfilled';
    if (source === 'legacy_unverified') provenance = ' · legacy';
    const title = `Entered time (${source})`;
    return `<div class="created-at-meta" title="${escAttr(title)}">Entered: ${escHtml(FLDesign.date(record.created_date))} ${escHtml(record.created_time)}${escHtml(provenance)}</div>`;
  }

  function saveExpandedPanels() {
    sessionStorage.setItem('expandedPanels', JSON.stringify([...state.expandedPanels]));
  }

  function isPanelExpanded(id) {
    return state.expandedPanels.has(id);
  }

  function togglePanel(id) {
    if (state.expandedPanels.has(id)) {
      state.expandedPanels.delete(id);
    } else {
      state.expandedPanels.add(id);
    }
    saveExpandedPanels();
    const header = document.querySelector(`.collapsible-header[data-panel="${id}"]`);
    const body = document.getElementById(id);
    if (header && body) {
      header.classList.toggle('expanded', isPanelExpanded(id));
      body.classList.toggle('expanded', isPanelExpanded(id));
    }
  }

  function showError(elementId, msg) {
    const el = document.getElementById(elementId);
    if (el) {
      el.textContent = String(msg||'').includes(FLDashboard.accessMessage())?FLDashboard.accessMessage():msg || 'Failed to load data.';
      el.classList.remove('hidden');
    }
  }

  function hideError(elementId) {
    // Hiding a message is not a successful refresh: only markRefreshed ends a
    // failure, so an export or a row action cannot make an old count look new.
    const el = document.getElementById(elementId);
    if (el) el.classList.add('hidden');
  }

  // ── Background-refresh failure registry (IMP-030) ──────────────────────
  // NOTIFY-011: a refresh that fails silently is the one attention item the
  // user cannot discover anywhere, because Promise.allSettled in refreshAll
  // swallows it and each loader catches its own error. A failed load adds its
  // key here and only the next successful load of the same data removes it.
  //
  // Keyed on the error element id, and deliberately allowlisted: modal and
  // per-action error elements (order-detail, the two modals, and the
  // mark-request-done failure that reuses `supply-requests-error`) are not
  // background refreshes and must not inflate the count.
  const REFRESH_ERROR_IDS = new Set([
    'production-error',
    'finished-goods-error',
    'batches-error',
    'ingredients-error',
    'shipments-error',
    'receipts-error',
    'daily-entries-error',
    'notes-error',
    'orders-error',
    'er-error',
    'supplies-inventory-error',
    'supply-requests-error',
    'today-tile',
    'stock-overview',
    'dispatchAttention',
  ]);

  function setRefreshFailed(key, failed) {
    if (!REFRESH_ERROR_IDS.has(key)) return;
    const failures = state.attention.failures;
    const had = failures.has(key);
    if (failed) { failures.add(key); state.attention.stale.add(key); }
    else failures.delete(key);
    finishLoad(key);
    if (had !== failures.has(key)) renderAttentionStrip();
  }

  // Call once the fresh data is in `state`. `complete` is false when the load
  // was narrowed by the tab's own filter and so cannot refresh the count.
  function markRefreshed(key, complete = true) {
    if (complete) {
      state.attention.asOf[key] = new Date();
      state.attention.stale.delete(key);
    }
    setRefreshFailed(key, false);
  }

  // Two loads of the same data can overlap. Only the newest may draw, clear a
  // failure or record one; the returned check says whether this is still it.
  function beginLoad(key) {
    const loads = state.loads ||= Object.create(null);
    const load = loads[key] ||= { newest: 0, pending: null };
    const mine = ++load.newest;
    // One promise per stretch of loading: it ends when the newest load ends.
    load.pending ||= new Promise(resolve => { load.finish = resolve; });
    return () => load.newest === mine;
  }

  function finishLoad(key) {
    const load = state.loads?.[key];
    if (!load?.pending) return;
    load.pending = null;
    load.finish();
  }

  // A refresh whose load was replaced by a newer one (a filter tapped meanwhile)
  // is only over when that newer one is.
  async function allLoadsFinished() {
    const pending = () => Object.values(state.loads || {}).map(load => load.pending).filter(Boolean);
    while (pending().length) await Promise.all(pending());
  }

  // ── Stall reporting (IMP-005) ──
  // FEEDBACK-003: a stationary indicator reads as a freeze, so a request that
  // exceeds the fetch timeout must change the UI to explain the stall and
  // offer a next step. Ordinary failures keep the existing message.
  function lastRefreshLabel() {
    if (!state.lastRefresh) return null;
    return state.lastRefresh.toLocaleString('en-US', {
      timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit', hour12: true
    }) + ' ET';
  }

  function showLoadError(elementId, prefix, error, retry) {
    const el = document.getElementById(elementId);
    if (!el) return;
    setRefreshFailed(elementId, true);
    const stalled = Boolean(window.FL && window.FL.isStall(error));
    if(error?.accessUnavailable){
      el.classList.remove('hidden');FLDashboard.renderAccess(el,retry);return;
    }
    if (!stalled) {
      showError(elementId, prefix + ': ' + ((error && error.message) || 'Failed to load data.'));
      return;
    }
    el.textContent = '';
    el.classList.remove('hidden');
    const asOf = lastRefreshLabel();
    const msg = document.createElement('span');
    msg.className = 'fl-stall-msg';
    msg.textContent = asOf
      ? 'Server not responding \u2014 showing data from ' + asOf + '.'
      : 'Server not responding after ' + Math.round(window.FL.DEFAULT_TIMEOUT_MS / 1000) + ' seconds.';
    el.appendChild(msg);
    if (typeof retry === 'function') {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'fl-stall-retry';
      btn.textContent = 'Retry';
      btn.addEventListener('click', () => {
        btn.disabled = true;
        btn.classList.add('is-submitting');
        btn.textContent = 'Retrying\u2026';
        Promise.resolve().then(retry).catch(() => {}).then(() => {
          if (btn.isConnected) {
            btn.disabled = false;
            btn.classList.remove('is-submitting');
            btn.textContent = 'Retry';
          }
        });
      });
      el.appendChild(btn);
    }
  }

  async function fetchAPI(path, options) {
    const headers = new Headers(options?.headers || {});
    headers.set("X-API-Key", await FLDashboard.key());
    const res = await FL.fetchWithTimeout(API_BASE + path, { ...options, headers });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(`HTTP ${res.status}: ${body}`);
    }
    return res.json();
  }

  // ── Tabs ──
  // Extracted from initTabs so the attention strip's deep links (IMP-030)
  // switch tabs through exactly the same path as a tab click — including the
  // Recent Entries polling start/stop, which a hand-rolled switch would miss.
  function activateTab(target, options = {}) {
    const route=new URL(location.href);
    route.searchParams.set('section',target);
    route.searchParams.delete('searchRecord');
    if(globalThis.FLLayout&&target!=='stock')route.searchParams.delete('view');
    history.replaceState({},'',route);
    state.currentTab = target;
    window.dispatchEvent(new CustomEvent('fl-tab-change', { detail: target }));
    document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === target));
    document.querySelectorAll('.tab-content').forEach(tc => tc.classList.toggle('active', tc.id === 'tab-' + target));
    if (target === 'recent') {
      openRecentEntries(options);
    } else {
      stopRecentEntriesPolling();
    }
  }

  function initTabs() {
    document.querySelectorAll('.tab').forEach(tab => {
      tab.addEventListener('click', () => activateTab(tab.dataset.tab));
    });
  }

  // ── Recent Entries (FR-12) ──
  function formatBusinessDate(value) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(String(value || ''))) return '—';
    // Business dates are calendar dates, never instants to be converted to ET.
    const date = new Date(`${value}T12:00:00Z`);
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'UTC', month: 'short', day: 'numeric', year: 'numeric'
    }).format(date);
  }

  function formatEnteredAt(value) {
    const raw = String(value || '');
    // The endpoint returns TIMESTAMPTZ. If a malformed timezone-naive value
    // ever reaches the browser, keep it visible without inventing an offset.
    if (!/(Z|[+-]\d{2}:\d{2})$/i.test(raw)) return raw || '—';
    const date = new Date(raw);
    if (Number.isNaN(date.getTime())) return raw;
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/New_York', month: 'short', day: 'numeric', year: 'numeric',
      hour: 'numeric', minute: '2-digit', hour12: true, timeZoneName: 'short'
    }).format(date);
  }

  function recentEntryLagChip(event) {
    const occurred = new Date(event.occurred_at || '');
    const entered = new Date(event.entered_at || '');
    if (Number.isNaN(occurred.getTime()) || Number.isNaN(entered.getTime())) return '';
    const lagMinutes = Math.round((entered.getTime() - occurred.getTime()) / 60000);
    if (Math.abs(lagMinutes) <= 60) return '';
    const absoluteMinutes = Math.abs(lagMinutes);
    const days = Math.floor(absoluteMinutes / 1440);
    const hours = Math.floor((absoluteMinutes % 1440) / 60);
    const minutes = absoluteMinutes % 60;
    const duration = days
      ? `${days}d${hours ? ` ${hours}h` : ''}`
      : `${hours}h${minutes ? ` ${minutes}m` : ''}`;
    const label = lagMinutes >= 0
      ? `Entered ${duration} later`
      : `Entered ${duration} before occurrence`;
    return `<span class="recent-entry-lag" title="${escAttr(`${absoluteMinutes} minute difference`)}">${escHtml(label)}</span>`;
  }

  function recentEntryBackfillBadge(event) {
    if (event.entry_backfilled !== true) return '';
    return '<span class="recent-entry-backfilled">Backfilled</span>';
  }

  // Presentation only: API enum values and ledger directions remain unchanged.
  function ledgerUnit(unit) {
    const label = String(unit || 'lb').trim() || 'lb';
    return /(^|[^a-z])(lbs?|pounds?)([^a-z]|$)/i.test(label) ? 'lb' : label;
  }

  function operationalLabel(value) {
    const labels = {
      adjusted_in: 'Stock added', adjusted_out: 'Stock removed',
      pack_output: 'Packed output', pack_input: 'Packing consumption',
      finished: 'Finished goods', make: 'Production', pack: 'Packing',
      ship: 'Shipment', receive: 'Receipt', adjust: 'Adjustment',
      received: 'Received', produced: 'Produced', packed: 'Packed', shipped: 'Shipped',
      ingredient: 'Ingredient', batch: 'Production batch', service: 'Service',
    };
    const text = String(value || 'Unknown').replaceAll('_', ' ');
    return labels[value] || text.charAt(0).toUpperCase() + text.slice(1);
  }

  function recentStatus(event) {
    if (event.event_kind === 'correction') {
      const type = String(event.event_type || '').toLowerCase();
      if (type === 'amend') return { label: 'Corrected', className: 'corrected' };
      if (type === 'void') return { label: 'Void', className: 'void' };
      if (type === 'restore') return { label: 'Restore', className: 'posted' };
    }
    const status = String(event.effective_status || 'unknown');
    return { label: status.charAt(0).toUpperCase() + status.slice(1), className: status.toLowerCase() };
  }

  function renderRecentEntries(events) {
    const feed = document.getElementById('recent-entries-feed');
    if (!events.length) {
      feed.innerHTML = '<div class="recent-entries-empty"><strong>No ledger entries yet.</strong><span>New entries will appear here automatically.</span></div>';
      return;
    }
    feed.innerHTML = events.map(event => {
      const status = recentStatus(event);
      const correction = event.correction;
      const isCorrection = event.event_kind === 'correction';
      const title = isCorrection
        ? `${status.label} of TX-${event.transaction_id}`
        : operationalLabel(event.transaction_type || 'Ledger entry');
      const lines = Array.isArray(event.lines) ? event.lines : [];
      const correctionDetail = correction
        ? `<div class="recent-entry-correction">${escHtml(status.label)} of TX-${escHtml(String(event.transaction_id))}${correction.reason ? ': ' + escHtml(correction.reason) : ''}</div>`
        : '';
      const linesHtml = lines.length
        ? `<ul class="recent-entry-lines">${lines.map(line => `<li><span class="recent-line-product">${escHtml(line.product_name || 'Unknown product')}</span><span class="recent-line-quantity">${escHtml(fmt(line.quantity))} ${escHtml(ledgerUnit(line.unit))}</span>${line.lot_code ? `<span class="recent-line-lot">Lot: ${escHtml(line.lot_code)}${line.on_hold ? ' <span class="badge stock-critical" data-on-hold>ON HOLD</span>' + FLDesign.holdWhy(line) : ''}</span>` : ''}</li>`).join('')}</ul>`
        : (isCorrection ? '<p class="recent-entry-no-lines">This correction references the original transaction; no separate ledger lines were created.</p>' : '');
      const timingFlags = recentEntryLagChip(event) + recentEntryBackfillBadge(event);
      // 105: a held lot shows on the card itself, without opening the ledger lines.
      const heldLots = [...new Set(lines.filter(line => line.on_hold).map(line => line.lot_code || ''))];
      const holdBadges = heldLots.map(code => ` <span class="badge stock-critical" data-on-hold-card>ON HOLD${code ? ' — lot ' + escHtml(code) : ''}</span>`).join('');
      return `<article class="recent-entry-card" data-event-id="${escAttr(event.event_id || '')}">
        <div class="recent-entry-topline">
          <div><h3>${escHtml(title)}</h3><p class="recent-entry-direction">${escHtml(operationalLabel(event.direction))}</p></div>
          <span class="recent-status-badge ${escAttr(status.className)}">${escHtml(status.label)}</span>
        </div>
        ${correctionDetail}
        <p class="recent-summary">${receiptIdentity(event)} · ${lines.length} ledger line${lines.length===1?'':'s'}${lines[0] ? ' · '+escHtml(lines[0].product_name || 'Unknown product')+' · '+escHtml(fmt(lines[0].quantity))+' '+escHtml(ledgerUnit(lines[0].unit)) : ''}${holdBadges}</p>
        <details class="record-details"><summary>View ledger lines and history</summary>${linesHtml}<a class="record-link" href="${escAttr('/history.html?'+new URLSearchParams({day:event.business_date || new Date(event.occurred_at).toLocaleDateString('en-CA',{timeZone:'America/New_York'}),transaction:event.transaction_id}))}">Open TX-${escHtml(String(event.transaction_id))} history →</a></details>
        <div class="recent-entry-dates"><span><strong>Occurred:</strong> ${escHtml(formatEnteredAt(event.occurred_at))}</span><span><strong>Entered:</strong> ${escHtml(formatEnteredAt(event.entered_at))}</span></div>
        ${timingFlags ? `<div class="recent-entry-timing-flags">${timingFlags}</div>` : ''}
      </article>`;
    }).join('');
    FLDesign.filterCards(document.getElementById('recent-search'), '.recent-entry-card');
  }

  async function refreshRecentEntries({ headers } = {}) {
    const feed = document.getElementById('recent-entries-feed');
    const status = document.getElementById('recent-entries-status');
    const button = document.getElementById('recent-entries-refresh');
    status.textContent = 'Loading recent entries…';
    feed.innerHTML = '<div class="recent-entries-loading">Loading the latest ledger events…</div>';
    button.classList.add('loading');
    button.disabled = true;
    try {
      const data = await fetchSalesAPI('/ledger/recent?limit=20', { headers });
      const events = Array.isArray(data.events) ? data.events : [];
      state.recentEntries.loaded = true;
      status.textContent = events.length ? `Showing ${events.length} most recently entered ledger events.` : 'No ledger entries have been recorded.';
      renderRecentEntries(events);
      return true;
    } catch (e) {
      status.textContent = 'Recent entries could not be loaded.';
      feed.innerHTML = `<div class="recent-entries-error">${e.accessUnavailable?'':'<strong>Unable to load recent entries.</strong>'}<span>${escHtml(e.message)}</span><button class="btn-refresh recent-entries-retry" type="button">Try again</button></div>`;
      feed.querySelector('.recent-entries-retry').addEventListener('click', refreshRecentEntries);
      return false;
    } finally {
      button.classList.remove('loading');
      button.disabled = false;
    }
  }

  function startRecentEntriesPolling() {
    if (state.recentEntries.pollTimer || document.hidden || state.currentTab !== 'recent') return;
    state.recentEntries.pollTimer = window.setInterval(() => {
      if (!document.hidden && state.currentTab === 'recent') refreshRecentEntries(BACKGROUND_READ);
    }, 60000);
  }

  function stopRecentEntriesPolling() {
    if (state.recentEntries.pollTimer) window.clearInterval(state.recentEntries.pollTimer);
    state.recentEntries.pollTimer = null;
  }

  function openRecentEntries(options = {}) {
    if (!state.recentEntries.loaded) refreshRecentEntries(options);
    startRecentEntriesPolling();
  }

  // ── Production Calendar ──
  function getCalendarParams() {
    if (state.calendarMode === 'month') {
      const now = new Date();
      const d = new Date(now.getFullYear(), now.getMonth() + state.calendarOffset, 1);
      const y = d.getFullYear();
      const m = String(d.getMonth() + 1).padStart(2, '0');
      return `month=${y}-${m}`;
    }
    if (globalThis.FLLayout) return 'days=31';
    const days = 5;
    const offset = state.calendarOffset * days;
    if (offset === 0) return `days=${days}`;
    // For past periods, we calculate the date range
    const now = new Date();
    const tz = 'America/New_York';
    const todayET = new Date(now.toLocaleString('en-US', { timeZone: tz }));
    const endDate = new Date(todayET);
    endDate.setDate(endDate.getDate() + offset);
    const startDate = new Date(endDate);
    startDate.setDate(startDate.getDate() - days + 1);
    const fmt2 = (dt) => `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, '0')}`;
    // Use month view with a custom range — fallback to larger day window
    const totalDays = -offset + days;
    return `days=${totalDays}`;
  }

  function updateCalendarLabel() {
    const label = document.getElementById('cal-range-label');
    const toggleBtn = document.getElementById('cal-toggle');
    if (state.calendarMode === 'month') {
      const now = new Date();
      const d = new Date(now.getFullYear(), now.getMonth() + state.calendarOffset, 1);
      label.textContent = globalThis.FLLayout ? d.toLocaleString(globalThis.FLLayout.locale(), {month:'long'}) : d.toLocaleString('en-US', { month: 'long', year: 'numeric' });
      toggleBtn.textContent = '5-Day View';
    } else {
      if (state.calendarOffset === 0) {
        label.textContent = 'Last 5 Days';
      } else {
        label.textContent = `${Math.abs(state.calendarOffset * 5)} days ago`;
      }
      toggleBtn.textContent = 'Month View';
    }
  }

  async function refreshProductionCalendar({ headers } = {}) {
    const latest = beginLoad('production-error');
    hideError('production-error');
    const container = document.getElementById('production-calendar');
    const detail = document.getElementById('production-calendar-detail');
    container.innerHTML = '<div class="loading-indicator">Loading production data...</div>';
    detail.innerHTML = '';
    detail.classList.add('hidden');
    updateCalendarLabel();
    try {
      const params = getCalendarParams();
      const data = await fetchAPI('/production?' + params, { headers });
      if (!latest()) return;
      // Page back by production days, not calendar days. The API caps rolling
      // reads at 31 days. Fetch whole earlier months only when needed.
      if (globalThis.FLLayout && state.calendarMode === 'rolling') {
        const today = plantToday();
        let cursor = new Date(Date.parse(today) - 30 * 86400000);
        const dates = new Map(data.days.map(d => [d.date, d]));
        while (globalThis.FLLayout.home.recentDays([...dates.values()], today, state.calendarOffset).length < 3
               && cursor.getUTCFullYear() >= 2026) {
          const month = cursor.toISOString().slice(0, 7);
          const page = await fetchAPI('/production?month=' + month, { headers });
          if (!latest()) return;
          page.days.forEach(d => dates.set(d.date, d));
          cursor = new Date(Date.parse(month + '-01') - 86400000);
        }
        data.days = [...dates.values()];
      }
      renderProductionCalendar(data, container);
      markRefreshed('production-error');
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('production-error', 'Failed to load production calendar', e, refreshProductionCalendar);
    }
  }

  function renderProductionCalendar(data, container) {
    const days = data.days || [];
    if (globalThis.FLLayout) return globalThis.FLLayout.home.production(days, plantToday(), state, container, productionTraceRow, updateProductionDaySelection, {getProductCategory,productionBatchCount,productionUnitCount});
    if (state.calendarMode === 'month') {
      container.classList.add('month-view');
    } else {
      container.classList.remove('month-view');
    }

    if (days.length === 0) {
      container.innerHTML = '<div class="loading-indicator">No production data for this period.</div>';
      return;
    }

    // If rolling 5-day view, ensure we show exactly 5 days (fill empty ones)
    const todayStr = new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
    let displayDays = days;

    if (state.calendarMode === 'rolling' && state.calendarOffset === 0) {
      // Build 5 days: today and 4 days back
      const dayMap = {};
      days.forEach(d => { dayMap[d.date] = d; });
      displayDays = [];
      for (let i = 4; i >= 0; i--) {
        const dt = new Date(todayStr + 'T12:00:00');
        dt.setDate(dt.getDate() - i);
        const ds = dt.toLocaleDateString('en-CA');
        if (dayMap[ds]) {
          displayDays.push(dayMap[ds]);
        } else {
          displayDays.push({
            date: ds,
            day_name: dt.toLocaleDateString('en-US', { weekday: 'long' }),
            batches: [],
            finished_goods: []
          });
        }
      }
    }

    const dayModels = displayDays.map(day => ({ day, summary: buildProductionDaySummary(day) }));
    state.productionCalendarDays = dayModels;
    if (!dayModels.some(model => (
      model.day.date === state.selectedProductionDate && model.summary.hasProduction
    ))) {
      state.selectedProductionDate = null;
    }

    let html = '';
    for (const model of dayModels) {
      const { day, summary } = model;
      const isToday = day.date === todayStr;
      const isSelected = day.date === state.selectedProductionDate;
      const classes = ['day-card'];
      if (isToday) classes.push('today');
      if (summary.hasProduction) classes.push('has-production', 'day-card-trigger');
      if (isSelected) classes.push('selected');
      if (!summary.hasProduction && state.calendarMode === 'month') classes.push('empty');

      if (summary.hasProduction) {
        html += `<button type="button" class="${classes.join(' ')}" data-production-date="${escAttr(day.date)}" aria-expanded="${isSelected}" aria-controls="production-calendar-detail">`;
      } else {
        html += `<div class="${classes.join(' ')}">`;
      }
      html += `<span class="day-card-date"><span class="day-name">${escHtml(day.day_name)}</span> &mdash; ${escHtml(FLDesign.date(day.date))}</span>`;

      if (summary.hasProduction) {
        if (summary.made.length > 0) {
          html += '<span class="calendar-summary-section"><span class="day-section-label">Made</span>';
          for (const group of summary.made) {
            html += `<span class="calendar-summary-row"><span class="production-category-label category-${escAttr(group.family)}">${escHtml(group.label)}</span><strong>${escHtml(formatProductionCount(group.count))}</strong></span>`;
          }
          html += '</span>';
        }
        if (summary.packed.length > 0) {
          html += '<span class="calendar-summary-section packed"><span class="day-section-label">Packed &middot; cases</span>';
          for (const group of summary.packed) {
            html += `<span class="calendar-summary-row"><span class="production-category-label category-${escAttr(group.family)}">${escHtml(group.label)}</span><strong>${escHtml(formatProductionCount(group.count))}</strong></span>`;
          }
          html += '</span>';
        }
        html += '<span class="day-card-detail-hint">View details</span>';
      } else {
        html += '<div class="no-production">No production</div>';
      }

      html += summary.hasProduction ? '</button>' : '</div>';
    }
    container.innerHTML = html;

    container.querySelectorAll('.day-card-trigger').forEach(card => {
      card.addEventListener('click', () => {
        const selectedDate = card.dataset.productionDate;
        state.selectedProductionDate = state.selectedProductionDate === selectedDate ? null : selectedDate;
        updateProductionDaySelection(container, true);
      });
    });
    updateProductionDaySelection(container, false);
  }

  function productionDetailDate(day) {
    if(globalThis.FLLayout)return globalThis.FLLayout.home.date(day.date,true);
    const parsed = new Date(`${day.date}T12:00:00`);
    if (Number.isNaN(parsed.getTime())) return day.date;
    return parsed.toLocaleDateString('en-US', {
      weekday: 'long', month: 'long', day: 'numeric', year: 'numeric'
    });
  }

  function productionTraceRow(item, kind, count) {
    // Only escaped strings enter this summary markup; fetched trace data uses textContent.
    return `<details class="production-trace" data-product-id="${escAttr(item.productId)}" data-kind="${kind}">
      <summary class="production-detail-row"><span class="production-detail-product">
        <span class="production-detail-name">${escHtml(item.name)}</span>
        ${item.sku ? `<span class="production-detail-sku">SKU ${escHtml(item.sku)}</span>` : ''}
      </span><span class="production-detail-count">${escHtml(count)}</span></summary>
      <div class="production-trace-panel" aria-live="polite"></div></details>`;
  }

  function renderMadeDetailRows(group) {
    return group.items.map(item => productionTraceRow(item, 'make',
      formatProductionUnit(item.count, group.singular, group.plural))).join('');
  }

  function renderPackedDetailRows(group) {
    return group.items.map(item => productionTraceRow(item, 'pack',
      formatProductionUnit(item.cases, 'case', 'cases'))).join('');
  }

  function traceText(parent, tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    parent.appendChild(node);
    return node;
  }

  function traceQuantity(item) {
    return Number(item.quantity).toLocaleString('en-US', { maximumFractionDigits: 4 }) + ' ' + item.unit;
  }

  // Display-only: one row per ingredient (and unit) from the lot lines the API
  // already returns. Each consumed item is one lot's posted quantity, so the
  // total is their plain sum; units are never mixed or converted.
  function groupConsumedByIngredient(consumed) {
    const groups = new Map();
    for (const item of consumed) {
      const key = `${item.product_id}|${item.unit}`;
      if (!groups.has(key)) {
        groups.set(key, { product_id: item.product_id, product_name: item.product_name, unit: item.unit, quantity: 0, lots: [] });
      }
      const group = groups.get(key);
      group.quantity = Math.round((group.quantity + Number(item.quantity)) * 1e6) / 1e6;
      group.lots.push(item);
    }
    return [...groups.values()];
  }

  function traceCell(row, tag, className, text) {
    const cell = traceText(row, tag, text);
    cell.className = className;
    return cell;
  }

  // Compare each ingredient's lot lines with the total recorded when the Make
  // posted (API `recorded_inputs`; null when nothing besides the lines was
  // recorded, so no comparison is made). The Quantity shown is always the lots
  // total; a difference only adds a warning. A recorded zero with no lots is not
  // a row (e.g. oat bran not used); a recorded amount with no lot lines is.
  function reconcileIngredients(consumed, recordedInputs) {
    const rows = groupConsumedByIngredient(consumed);
    if (!Array.isArray(recordedInputs)) return rows;
    const recorded = new Map(recordedInputs.map(item => [String(item.product_id), item]));
    const differs = (a, b) => a.unit !== b.unit || Math.abs(Number(a.quantity) - Number(b.quantity)) > 1e-4;
    for (const row of rows) {
      const record = recorded.get(String(row.product_id));
      if (!record) {
        row.warning = `No recorded total · Lots total ${traceQuantity(row)}`;
      } else {
        record.matched = true;
        if (differs(record, row)) row.warning = `Recorded ${traceQuantity(record)} · Lots total ${traceQuantity(row)}`;
      }
    }
    for (const record of recorded.values()) {
      if (record.matched || Math.abs(Number(record.quantity)) <= 1e-4) continue;
      rows.push({ product_id: record.product_id, product_name: record.product_name || `Product ${record.product_id}`,
                  unit: record.unit, quantity: null, lots: [],
                  warning: `Recorded ${traceQuantity(record)} · No lot lines` });
    }
    return rows;
  }

  let ingredientWarningId = 0;

  function renderIngredientTable(panel, consumed, recordedInputs) {
    const table = document.createElement('table');
    table.className = 'ingredient-table';
    const colgroup = document.createElement('colgroup');
    for (const name of ['ingredient-name-col', 'ingredient-qty-col', 'ingredient-lots-col']) {
      const col = document.createElement('col');
      col.className = name;
      colgroup.appendChild(col);
    }
    table.appendChild(colgroup);
    const headRow = table.createTHead().insertRow();
    traceCell(headRow, 'th', 'ingredient-name-head', 'Ingredient').scope = 'col';
    traceCell(headRow, 'th', 'ingredient-qty-head', 'Quantity').scope = 'col';
    traceCell(headRow, 'th', 'ingredient-lots', 'Lot Information').scope = 'col';
    const body = table.createTBody();
    for (const group of reconcileIngredients(consumed, recordedInputs)) {
      const row = body.insertRow();
      row.className = 'ingredient-row';
      traceCell(row, 'th', 'ingredient-name', group.product_name).scope = 'row';
      const qty = traceCell(row, 'td', 'ingredient-qty', group.quantity === null ? '—' : traceQuantity(group).replace(' ', '\u00a0'));
      const lots = traceCell(row, 'td', 'ingredient-lots', '');
      if (group.warning) {
        // Shown in both views: hover gives the title, tap/Enter opens the note row.
        const noteRow = body.insertRow();
        noteRow.className = 'qty-warning-row';
        noteRow.id = `ingredient-warning-${++ingredientWarningId}`;
        noteRow.hidden = true;
        const note = traceCell(noteRow, 'td', 'qty-warning-note', group.warning);
        note.colSpan = 3;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'qty-warning';
        button.textContent = '⚠︎';
        button.title = group.warning;
        button.setAttribute('aria-label', `Lots differ from the recorded total: ${group.warning}`);
        button.setAttribute('aria-expanded', 'false');
        button.setAttribute('aria-controls', noteRow.id);
        button.addEventListener('click', () => {
          noteRow.hidden = !noteRow.hidden;
          button.setAttribute('aria-expanded', String(!noteRow.hidden));
        });
        qty.appendChild(button);
      }
      if (!group.lots.length) traceText(lots, 'span', 'No lot lines recorded').className = 'ingredient-lot';
      for (const lot of group.lots) {
        const parts = [lot.lot_code];
        // No-break spaces keep "Supplier 260901" and "80 lb" whole; lines wrap at the dots.
        if (lot.supplier_name) parts.push('Supplier: ' + lot.supplier_name);
        if (lot.supplier_lot_code) parts.push('Supplier\u00a0' + lot.supplier_lot_code);
        else if (lot.supplier_lots?.length) parts.push('Supplier lots ' + lot.supplier_lots.join(', ') + ' (pooled)');
        if (group.lots.length > 1) parts.push(traceQuantity(lot).replace(' ', '\u00a0'));
        traceText(lots, 'span', parts.join(' · ')).className = 'ingredient-lot';
        wrongLotNotes(lots, lot);
      }
    }
    panel.appendChild(table);
  }

  // Wrong-lot corrections (118): the other lot, next to the lot that was recorded.
  function wrongLotNotes(host, lot) {
    for (const note of lot.wrong_lot || []) {
      const p = traceText(host, 'span', note.label);
      p.className = 'ingredient-lot';
      p.title = note.label_es;
      p.dataset.wrongLot = note.link;
    }
  }

  function renderProductionTrace(panel, data, packedBatch) {
    panel.replaceChildren();
    if (!data.transactions.length) {
      traceText(panel, 'p', 'No posted production found for this selection.');
      return;
    }
    if (data.kind === 'make' && !packedBatch) {
      // Made rows: compact Ingredient | Quantity | Lot Information table per
      // record. The day subtotals are not repeated; the Quantity column carries them.
      for (const transaction of data.transactions) {
        traceText(panel, 'h6', `Made #${transaction.transaction_id}`);
        if (!transaction.consumed.length) traceText(panel, 'p', 'No consumed lots recorded.');
        else renderIngredientTable(panel, transaction.consumed, transaction.recorded_inputs);
      }
      return;
    }
    for (const transaction of data.transactions) {
      traceText(panel, 'h6', `${data.kind === 'pack' ? 'Packed' : 'Made'} #${transaction.transaction_id}`);
      if (!transaction.consumed.length) traceText(panel, 'p', 'No consumed lots recorded.');
      for (const item of transaction.consumed) {
        const label = `${item.product_name} · Lot ${item.lot_code}${item.supplier_lot_code ? ' · Supplier lot ' + item.supplier_lot_code : item.supplier_lots?.length ? ' · Supplier lots ' + item.supplier_lots.join(', ') + ' (pooled)' : ''} · ${traceQuantity(item)}`;
        if (data.kind === 'pack' && item.product_type === 'batch') {
          const batch = document.createElement('details');
          batch.className = 'production-trace';
          panel.appendChild(batch);
          traceText(batch, 'summary', label);
          const nested = document.createElement('div');
          nested.className = 'production-trace-panel';
          nested.setAttribute('aria-live', 'polite');
          batch.appendChild(nested);
          bindProductionTrace(batch, nested, new URLSearchParams({ lot_id: item.lot_id }), item);
        } else {
          traceText(panel, 'p', label);
        }
        wrongLotNotes(panel, item);
      }
    }
    if (data.subtotals.length) {
      traceText(panel, 'h6', packedBatch
        ? `Ingredients in full batch (this pack used ${traceQuantity(packedBatch)})`
        : data.kind === 'make' ? 'Ingredient subtotals' : 'Consumed subtotals');
      for (const item of data.subtotals) traceText(panel, 'p', `${item.product_name} · ${traceQuantity(item)}`);
    }
  }

  function bindProductionTrace(details, panel, params, packedBatch) {
    let loading = false;
    let loaded = false;
    async function load() {
      if (loading || loaded || !details.open) return;
      loading = true;
      panel.replaceChildren();
      traceText(panel, 'p', 'Loading consumed lots…');
      panel.setAttribute('aria-busy', 'true');
      try {
        const data = await fetchAPI('/production/trace?' + params, {
          headers: { 'X-API-Key': await FLDashboard.key() }
        });
        renderProductionTrace(panel, data, packedBatch);
        loaded = true;
      } catch (error) {
        panel.replaceChildren();
        traceText(panel, 'p', error.accessUnavailable?error.message:'Could not load consumed lots. Try again.');
        const retry = traceText(panel, 'button', 'Retry');
        retry.type = 'button';
        retry.addEventListener('click', load);
      } finally {
        loading = false;
        panel.removeAttribute('aria-busy');
      }
    }
    details.addEventListener('toggle', load);
  }

  function renderProductionDetailFamily(family) {
    let html = `<section class="production-detail-family family-${escAttr(family.key)}">`;
    html += `<h4>${escHtml(family.label)}</h4>`;
    if (family.made) {
      html += `<section class="production-detail-subsection"><h5>${escHtml(family.made.detailLabel)}</h5>`;
      html += renderMadeDetailRows(family.made);
      html += '</section>';
    }
    for (const group of family.packed) {
      html += `<section class="production-detail-subsection"><h5>${escHtml(group.detailLabel)}</h5>`;
      html += renderPackedDetailRows(group);
      html += '</section>';
    }
    html += '</section>';
    return html;
  }

  // Summary | Full Traceability only shows or hides the Lot Information column.
  const PRODUCTION_DETAIL_VIEW_KEY = 'fl-production-detail-view';

  function readProductionDetailView() {
    try {
      return localStorage.getItem(PRODUCTION_DETAIL_VIEW_KEY) === 'full' ? 'full' : 'summary';
    } catch (_) {
      return 'summary';
    }
  }

  function applyProductionDetailView(detail, view) {
    detail.dataset.view = view === 'full' ? 'full' : 'summary';
    detail.querySelectorAll('.production-view-toggle button').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.view === detail.dataset.view));
    });
  }

  function updateProductionDaySelection(container, shouldScroll) {
    container.querySelectorAll('.day-card-trigger').forEach(card => {
      const isSelected = card.dataset.productionDate === state.selectedProductionDate;
      card.classList.toggle('selected', isSelected);
      card.setAttribute('aria-expanded', String(isSelected));
    });

    const detail = document.getElementById('production-calendar-detail');
    const model = state.productionCalendarDays.find(item => (
      item.day.date === state.selectedProductionDate
    ));
    if (!model) {
      detail.innerHTML = '';
      detail.classList.add('hidden');
      return;
    }

    let html = '<div class="production-detail-header">';
    html += '<div><div class="production-detail-eyebrow">Production detail</div>';
    html += `<h3>${escHtml(productionDetailDate(model.day))}</h3></div>`;
    html += '<button type="button" class="btn-sm production-detail-close" aria-label="Close production detail">Close</button>';
    html += '</div>';
    html += '<div class="production-view-toggle" role="group" aria-label="Made ingredient detail">';
    for (const [view, text] of [['summary', 'Summary'], ['full', 'Full Traceability']]) {
      html += `<button type="button" class="btn-sm" data-view="${view}" aria-pressed="false">${text}</button>`;
    }
    html += '</div>';

    html += '<div class="production-detail-grid">';
    if(model.trace) html+=model.trace();
    else for (const family of model.summary.families) html += renderProductionDetailFamily(family);
    html += '</div>';

    detail.innerHTML = html;
    if (model.trace && document.documentElement.lang === 'es') {
      detail.querySelector('.production-detail-eyebrow').textContent='Detalle de producción';
      const close=detail.querySelector('.production-detail-close');
      close.ariaLabel=close.textContent='Cerrar';
      detail.querySelector('.production-view-toggle').ariaLabel='Detalle de ingredientes';
      detail.querySelector('[data-view=summary]').textContent='Resumen';
      detail.querySelector('[data-view=full]').textContent='Trazabilidad completa';
    }
    detail.classList.remove('hidden');
    applyProductionDetailView(detail, readProductionDetailView());
    detail.querySelectorAll('.production-view-toggle button').forEach(button => {
      button.addEventListener('click', () => {
        applyProductionDetailView(detail, button.dataset.view);
        try { localStorage.setItem(PRODUCTION_DETAIL_VIEW_KEY, button.dataset.view); } catch (_) { /* view still switches */ }
      });
    });
    detail.querySelectorAll('.production-trace[data-product-id]').forEach(row => {
      bindProductionTrace(row, row.querySelector('.production-trace-panel'), new URLSearchParams({
        product_id: row.dataset.productId, kind: row.dataset.kind,
        start_date: model.day.date, end_date: model.day.date
      }));
    });
    detail.querySelector('.production-detail-close').addEventListener('click', () => {
      state.selectedProductionDate = null;
      updateProductionDaySelection(container, false);
    });
    if (shouldScroll) detail.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  // ── Finished Goods Inventory ──
  async function refreshFinishedGoods({ headers } = {}) {
    const latest = beginLoad('finished-goods-error');
    hideError('finished-goods-error');
    const container = document.getElementById('finished-goods-panels');
    container.innerHTML = '<div class="loading-indicator">Loading finished goods...</div>';
    try {
      const data = await fetchAPI(FLArchive.withArchivedQuery('/inventory/finished-goods', FLArchive.showArchived('finished-goods')), { headers });
      if (!latest()) return;
      renderFinishedGoodsPanels(data, container);
      markRefreshed('finished-goods-error');
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('finished-goods-error', 'Failed to load finished goods', e, refreshFinishedGoods);
    }
  }

  function renderFinishedGoodsPanels(data, container) {
    const panels = data.panels || [];
    const canArchive = FLArchive.canArchive();
    let html = FLArchive.toolbar('finished-goods');
    for (const panel of panels) {
      // Archived SKUs are sent only with "Show archived"; a panel left with
      // nothing active and nothing missing is dropped rather than rendered
      // empty (with "Show archived" it is kept and marked).
      const archivedOnly = (panel.archived_skus || []).length > 0
        && (panel.products || []).length === 0
        && (panel.missing_skus || []).length === 0;
      if (archivedOnly) continue;
      const panelId = 'fg-' + panel.id;
      const expanded = isPanelExpanded(panelId);
      html += `<div class="collapsible-header${expanded ? ' expanded' : ''}" data-panel="${panelId}">`;
      const palletRatio = CASES_PER_PALLET[panel.id];
      const ratioNote = palletRatio ? ` <span class="pallet-ratio">${palletRatio}/pallet</span>` : '';
      html += `<h3>${escHtml(panel.title)} <span class="panel-count">(${panel.products.filter(x => !x.archived).length} SKUs)</span>${ratioNote}${panel.all_archived ? ' ' + FLArchive.tag() : ''}</h3>`;
      html += `<span class="chevron"></span></div>`;
      html += `<div id="${panelId}" class="collapsible-body${expanded ? ' expanded' : ''}">`;

      if (panel.products.length > 0) {
        html += '<div class="table-scroll"><table class="inv-table"><thead><tr><th>Product</th><th class="num">On Hand (lb)</th><th>Cases</th><th class="num">Pallets</th></tr></thead><tbody>';
        for (const p of panel.products) {
          const rowId = panelId + '-' + p.product_name.replace(/\W/g, '_');
          const caseWt = p.case_weight_lb || panel.case_weight_lb;
          const cases = inventoryUnitCount(p.on_hand_lbs, caseWt);
          const archItem = { product_id: p.product_id, name: p.product_name, archived: !!p.archived };
          html += `<tr class="expandable${FLArchive.rowClass(archItem)}" data-expand="${rowId}">`;
          html += `<td>${FLArchive.rowCheckbox('finished-goods', archItem, canArchive)}${escHtml(p.product_name)} ${lotHistoryLink(p.product_id, p.product_name)}${FLArchive.rowControls('finished-goods', archItem, canArchive)}</td>`;
          html += `<td class="num">${fmt(p.on_hand_lbs)} lb${cases !== null ? ` (${fmtInt(cases)} × ${fmtWt(caseWt)} lb)` : ''}</td>`;
          html += `<td>${cases !== null ? `<span class="badge ${caseBadgeClass(cases)}">${fmtInt(cases)} cases</span>` : ''}</td>`;
          html += `<td class="num">${fmtPallets(cases, panel.id, caseWt)}</td>`;
          html += `</tr>`;
          // Lot breakdown
          html += `<tbody class="lot-breakdown" id="${rowId}">`;
          if (p.lots && p.lots.length > 0) {
            for (const lot of p.lots) {
              const lotUc = lot.unit_count;
              const lotQty = lotUc != null ? fmt(lot.on_hand_lbs) + ' lb &middot; ' + fmtInt(lotUc) + ' units' : fmt(lot.on_hand_lbs) + ' lb';
              html += `<tr class="lot-row"><td><span class="lot-link" data-lot="${escHtml(lot.lot_code)}" data-product-id="${lot.product_id || ''}">${escHtml(lot.lot_code)}</span>${lot.on_hold ? ' <span class="badge stock-critical" data-on-hold>ON HOLD</span>' + FLDesign.holdWhy(lot) : ''}</td>`;
              html += `<td class="num">${lotQty}</td><td></td><td></td></tr>`;
            }
          } else {
            html += `<tr class="lot-row"><td colspan="4" style="color:var(--text-muted)">No lots on hand</td></tr>`;
          }
          html += `</tbody>`;
        }
        html += '</tbody></table></div>';
      } else {
        html += '<div class="loading-indicator">No inventory on hand.</div>';
      }

      if (panel.missing_skus && panel.missing_skus.length > 0) {
        html += '<div class="missing-list"><strong>Missing SKUs:</strong> ' + panel.missing_skus.map(escHtml).join(', ') + '</div>';
      }

      html += '</div>';
    }
    container.innerHTML = html;
    bindCollapsibles(container);
    bindExpandableRows(container);
    bindLotLinks(container);
    FLArchive.bind(container, 'finished-goods', refreshFinishedGoods, message => showArchiveError('finished-goods-error', message));
  }

  function showArchiveError(id, message) {
    const el = document.getElementById(id);
    if (!el) { alert(message); return; }
    el.textContent = message;
    el.classList.remove('hidden');
  }

  // ── Batch Inventory ──
  async function refreshBatchInventory({ headers } = {}) {
    const latest = beginLoad('batches-error');
    hideError('batches-error');
    const container = document.getElementById('batch-inventory');
    container.innerHTML = '<div class="loading-indicator">Loading batch inventory...</div>';
    try {
      const data = await fetchAPI(FLArchive.withArchivedQuery('/inventory/batches', FLArchive.showArchived('batches')), { headers });
      if (!latest()) return;
      renderBatchInventory(data, container);
      markRefreshed('batches-error');
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('batches-error', 'Failed to load batch inventory', e, refreshBatchInventory);
    }
  }

  const BATCH_FAMILY_ORDER = ['coconut', 'granola', 'graham', 'chips', 'sprinkles', 'other'];
  const BATCH_FAMILY_LABELS = {
    coconut: 'Coconut',
    granola: 'Granola',
    graham: 'Graham',
    chips: 'Chips',
    sprinkles: 'Sprinkles',
    other: 'Other'
  };

  function estimatedBatchesOnHand(batch) {
    if (batch == null) return null;
    if (batch.batch_count != null && batch.batch_count !== '') {
      const provided = Number(batch.batch_count);
      if (Number.isFinite(provided)) return provided;
    }
    const onHand = Number(batch.on_hand_lbs);
    if (!Number.isFinite(onHand)) return null;
    const made = Number(batch.made_unit_size_lbs);
    if (Number.isFinite(made) && made > 0) return onHand / made;
    const base = Number(batch.standard_batch_size_lbs);
    if (!Number.isFinite(base) || base <= 0) return null;
    const yieldMul = Number(batch.yield_multiplier);
    const multiplier = Number.isFinite(yieldMul) && yieldMul > 0 ? yieldMul : 1;
    return onHand / (base * multiplier);
  }

  function renderBatchFamilyTable(batches, canArchive = false) {
    let html = '<div class="table-scroll"><table class="inv-table"><thead><tr><th>Batch</th><th class="num">On Hand (lb)</th><th>Est. Batches</th></tr></thead><tbody>';
    for (const b of batches) {
      const rowId = 'batch-' + b.product_name.replace(/\W/g, '_');
      const estRaw = estimatedBatchesOnHand(b);
      const estBatches = estRaw == null ? null : Number(estRaw).toFixed(1);
      const archItem = { product_id: b.product_id, name: b.product_name, archived: !!b.archived };
      html += `<tr class="expandable${FLArchive.rowClass(archItem)}" data-expand="${rowId}">`;
      html += `<td>${FLArchive.rowCheckbox('batches', archItem, canArchive)}${escHtml(b.product_name)}${FLArchive.rowControls('batches', archItem, canArchive)}</td>`;
      html += `<td class="num">${fmt(b.on_hand_lbs)}</td>`;
      html += `<td>`;
      if (estBatches !== null) {
        const n = Number(estBatches);
        const batchClass = n >= 5 ? 'stock-healthy' : n >= 2 ? 'stock-low' : 'stock-critical';
        html += `<span class="badge ${batchClass}">${estBatches} batches</span>`;
      } else {
        html += `<span class="badge unknown">batches: unknown</span>`;
      }
      html += `</td></tr>`;
      html += `<tbody class="lot-breakdown" id="${rowId}">`;
      if (b.lots && b.lots.length > 0) {
        for (const lot of b.lots) {
          const bc = lot.batch_count != null
            ? lot.batch_count
            : estimatedBatchesOnHand({
                on_hand_lbs: lot.on_hand_lbs,
                made_unit_size_lbs: b.made_unit_size_lbs,
                standard_batch_size_lbs: lot.default_batch_lb || b.standard_batch_size_lbs,
                yield_multiplier: b.yield_multiplier
              });
          const lotQty = bc != null
            ? fmt(lot.on_hand_lbs) + ' lb &middot; ' + Number(bc).toFixed(1) + ' batches'
            : fmt(lot.on_hand_lbs) + ' lb';
          html += `<tr class="lot-row"><td><span class="lot-link" data-lot="${escHtml(lot.lot_code)}" data-product-id="${lot.product_id || ''}">${escHtml(lot.lot_code)}</span>${lot.on_hold ? ' <span class="badge stock-critical" data-on-hold>ON HOLD</span>' + FLDesign.holdWhy(lot) : ''}</td>`;
          html += `<td class="num">${lotQty}</td><td></td></tr>`;
        }
      } else {
        html += `<tr class="lot-row"><td colspan="3" style="color:var(--text-muted)">No lots on hand</td></tr>`;
      }
      html += `</tbody>`;
    }
    html += '</tbody></table></div>';
    return html;
  }

  function renderBatchInventory(data, container) {
    const batches = data.batches || [];
    const canArchive = FLArchive.canArchive();
    let html = FLArchive.toolbar('batches');
    if (batches.length > 0) {
      const grouped = {};
      for (const b of batches) {
        const family = BATCH_FAMILY_ORDER.includes(b.production_family) ? b.production_family : 'other';
        if (!grouped[family]) grouped[family] = [];
        grouped[family].push(b);
      }
      const familiesPresent = BATCH_FAMILY_ORDER.filter(key => grouped[key] && grouped[key].length);
      const showFamilyHeadings = familiesPresent.length > 1;
      for (const family of familiesPresent) {
        if (showFamilyHeadings) {
          html += `<h3 class="batch-family-heading family-${family}">${escHtml(BATCH_FAMILY_LABELS[family] || family)}</h3>`;
        }
        html += renderBatchFamilyTable(grouped[family], canArchive);
      }
    } else {
      html += '<div class="loading-indicator">No batch inventory on hand.</div>';
    }

    if (data.missing_skus && data.missing_skus.length > 0) {
      html += '<div class="missing-list"><strong>Missing SKUs:</strong> ' + data.missing_skus.map(escHtml).join(', ') + '</div>';
    }

    container.innerHTML = html;
    bindExpandableRows(container);
    bindLotLinks(container);
    FLArchive.bind(container, 'batches', refreshBatchInventory, message => showArchiveError('batches-error', message));
  }

  // ── Ingredients ──
  async function refreshIngredients({ headers } = {}) {
    const latest = beginLoad('ingredients-error');
    hideError('ingredients-error');
    const container = document.getElementById('ingredients-panels');
    container.innerHTML = '<div class="loading-indicator">Loading ingredients...</div>';
    try {
      const data = await fetchAPI(FLArchive.withArchivedQuery('/inventory/ingredients', FLArchive.showArchived('ingredients')), { headers });
      if (!latest()) return;
      renderIngredients(data, container);
      markRefreshed('ingredients-error');
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('ingredients-error', 'Failed to load ingredients', e, refreshIngredients);
    }
  }

  function renderIngredients(data, container) {
    const categories = data.categories || [];
    const canArchive = FLArchive.canArchive();
    let html = FLArchive.toolbar('ingredients');
    for (const cat of categories) {
      const panelId = 'ing-' + cat.id;
      const expanded = isPanelExpanded(panelId);
      html += `<div class="collapsible-header${expanded ? ' expanded' : ''}" data-panel="${panelId}">`;
      html += `<h3>${escHtml(cat.title)} <span class="ingredient-header-count">Total SKUs: ${cat.total_skus_expected}</span>${cat.all_archived ? ' ' + FLArchive.tag() : ''}</h3>`;
      html += `<span class="chevron"></span></div>`;
      html += `<div id="${panelId}" class="collapsible-body${expanded ? ' expanded' : ''}">`;

      if (cat.items.length > 0) {
        const itemUnits = cat.items.map(item => String(item.uom || cat.unit || 'lb').trim() || 'lb');
        const uniqueUnits = [...new Set(itemUnits)];
        const headerUnit = uniqueUnits.length === 1 ? uniqueUnits[0] : null;
        const qtyHeader = headerUnit ? `On Hand (${escHtml(headerUnit)})` : 'On Hand';
        html += `<div class="table-scroll"><table class="inv-table"><thead><tr><th>Ingredient</th><th class="num">${qtyHeader}</th></tr></thead><tbody>`;
        for (const item of cat.items) {
          const rowId = panelId + '-' + item.name.replace(/\W/g, '_');
          const uom = String(item.uom || cat.unit || 'lb').trim() || 'lb';
          const qtyLabel = headerUnit ? fmt(item.on_hand) : `${fmt(item.on_hand)} ${escHtml(uom)}`;
          const archItem = { product_id: item.product_id, name: item.name, archived: !!item.archived };
          html += `<tr class="expandable${FLArchive.rowClass(archItem)}" data-expand="${rowId}">`;
          html += `<td>${FLArchive.rowCheckbox('ingredients', archItem, canArchive)}${escHtml(item.name)} ${lotHistoryLink(item.product_id, item.name)}${FLArchive.rowControls('ingredients', archItem, canArchive)}</td><td class="num">${qtyLabel}</td>`;
          html += `</tr>`;
          // Lot breakdown
          html += `<tbody class="lot-breakdown" id="${rowId}">`;
          if (item.lots && item.lots.length > 0) {
            for (const lot of item.lots) {
              const lotUom = String(lot.uom || uom).trim() || uom;
              const lotQty = headerUnit ? fmt(lot.on_hand_lbs) : `${fmt(lot.on_hand_lbs)} ${escHtml(lotUom)}`;
              html += `<tr class="lot-row"><td><span class="lot-link" data-lot="${escHtml(lot.lot_code)}" data-product-id="${lot.product_id || ''}">${escHtml(lot.lot_code)}</span></td>`;
              html += `<td class="num">${lotQty}</td></tr>`;
            }
          } else {
            html += `<tr class="lot-row"><td colspan="2" style="color:var(--text-muted)">No lots on hand</td></tr>`;
          }
          html += `</tbody>`;
        }
        html += '</tbody></table></div>';
      } else {
        html += '<div class="loading-indicator">No inventory on hand.</div>';
      }

      if (cat.missing_skus && cat.missing_skus.length > 0) {
        html += '<div class="missing-list"><strong>Missing SKUs:</strong> ' + cat.missing_skus.map(escHtml).join(', ') + '</div>';
      }

      html += '</div>';
    }
    container.innerHTML = html;
    bindCollapsibles(container);
    bindExpandableRows(container);
    bindLotLinks(container);
    FLArchive.bind(container, 'ingredients', refreshIngredients, message => showArchiveError('ingredients-error', message));
  }

  // ── Activity: show-more truncation (display-only; full data already fetched) ──
  const ACTIVITY_PREVIEW_ROWS = 4;

  function overflowClass(idx) {
    return idx >= ACTIVITY_PREVIEW_ROWS ? ' overflow-row overflow-hidden' : '';
  }

  function showMoreFooter(total, colspan) {
    const hidden = total - ACTIVITY_PREVIEW_ROWS;
    if (hidden <= 0) return '';
    const label = `Show all (${hidden} more)`;
    return `<tfoot><tr class="show-more-row"><td colspan="${colspan}"><button type="button" class="show-more-btn" data-more-label="${escAttr(label)}">${escHtml(label)}</button></td></tr></tfoot>`;
  }

  function bindShowMore(container) {
    container.querySelectorAll('.show-more-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const table = btn.closest('table');
        const expand = !btn.classList.contains('expanded');
        table.querySelectorAll('tr.overflow-row').forEach(tr => tr.classList.toggle('overflow-hidden', !expand));
        btn.classList.toggle('expanded', expand);
        btn.textContent = expand ? 'Show less' : btn.dataset.moreLabel;
      });
    });
  }

  // ── Activity: Shipments ──
  async function refreshShipments({ headers } = {}) {
    const latest = beginLoad('shipments-error');
    hideError('shipments-error');
    const container = document.getElementById('shipments-table');
    container.innerHTML = '<div class="loading-indicator">Loading shipments...</div>';
    try {
      const data = await fetchAPI('/activity/shipments?limit=100', { headers });
      if (!latest()) return;
      renderShipments(data, container);
      markRefreshed('shipments-error');
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('shipments-error', 'Failed to load shipments', e, refreshShipments);
    }
  }

  function receiptIdentity(row) {
    const number = row.receipt_number;
    return number ? `<a class="record-id" href="${escAttr(FLReceipts.link(number))}">${escHtml(number)}</a>` : `<span class="muted">Legacy TX-${escHtml(String(row.transaction_id))}</span>`;
  }

  function renderShipments(data, container) {
    const shipments = data.shipments || [];
    if (shipments.length === 0) {
      container.innerHTML = '<div class="loading-indicator">No shipments found.</div>';
      return;
    }
    let html = '<div class="table-scroll"><table class="activity-table"><thead><tr><th>Occurred / Entered</th><th>Product(s)</th><th class="num">Qty (lb)</th><th>Customer</th><th>Ref</th></tr></thead><tbody>';
    for (const [idx, s] of shipments.entries()) {
      const rowId = 'ship-' + s.transaction_id;
      const products = (s.lines || []).map(l => l.product_name).filter(Boolean);
      const uniqueProducts = [...new Set(products)];
      html += `<tr class="expandable${overflowClass(idx)}" data-expand="${rowId}">`;
      html += `<td data-sort-value="${escAttr(FLDesign.dateSortKey(s.date,s.time))}"><div>${receiptIdentity(s)}</div><div>${escHtml(FLDesign.date(s.date))} ${escHtml(s.time)}</div>${createdAtMeta(s)}</td>`;
      html += `<td>${uniqueProducts.map(escHtml).join(', ')}</td>`;
      html += `<td class="num">${s.total_units ? fmt(s.total_lbs) + ' lb &middot; ' + fmtInt(s.total_units) + ' units' : fmt(s.total_lbs) + ' lb'}</td>`;
      html += `<td>${escHtml(s.customer_name || '\u2014')}</td>`;
      html += `<td>${escHtml(s.order_reference || '\u2014')}${s.bol_reference?'<br>'+escHtml(s.bol_reference):''}</td>`;
      html += `</tr>`;
      // Detail row
      html += `<tr class="activity-detail${overflowClass(idx)}" id="${rowId}"><td colspan="5">`;
      if (s.lines && s.lines.length > 0) {
        html += '<strong>Lots:</strong><br>';
        for (const l of s.lines) {
          const absQty = Math.abs(l.quantity_lb);
          const uc = l.unit_count;
          const qtyStr = uc ? fmt(absQty) + ' lb &middot; ' + fmtInt(uc) + ' units' : fmt(absQty) + ' lb';
          html += `<span class="lot-link" data-lot="${escHtml(l.lot_code)}" data-product-id="${l.product_id || ''}">${escHtml(l.lot_code)}</span> \u2014 ${escHtml(l.product_name)}: ${qtyStr}<br>`;
        }
      }
      if (s.notes) html += `<br><strong>Notes:</strong> ${escHtml(s.notes)}`;
      html += `</td></tr>`;
    }
    html += '</tbody>' + showMoreFooter(shipments.length, 5) + '</table></div>';
    container.innerHTML = html;
    bindExpandableRows(container);
    bindLotLinks(container);
    bindShowMore(container);
  }

  // ── Activity: Receipts ──
  async function refreshReceipts({ headers } = {}) {
    const latest = beginLoad('receipts-error');
    hideError('receipts-error');
    const container = document.getElementById('receipts-table');
    container.innerHTML = '<div class="loading-indicator">Loading receipts...</div>';
    try {
      const data = await fetchAPI('/activity/receipts?limit=100', { headers });
      if (!latest()) return;
      renderReceipts(data, container);
      markRefreshed('receipts-error');
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('receipts-error', 'Failed to load receipts', e, refreshReceipts);
    }
  }

  function renderReceipts(data, container) {
    const receipts = data.receipts || [];
    if (receipts.length === 0) {
      container.innerHTML = '<div class="loading-indicator">No receipts found.</div>';
      return;
    }
    let html = '<div class="table-scroll"><table class="activity-table"><thead><tr><th>Occurred / Entered</th><th>Product(s)</th><th class="num">Qty (lb)</th><th>Supplier</th><th>BOL</th></tr></thead><tbody>';
    for (const [idx, r] of receipts.entries()) {
      const rowId = 'recv-' + r.transaction_id;
      const products = (r.lines || []).map(l => l.product_name).filter(Boolean);
      const uniqueProducts = [...new Set(products)];
      html += `<tr class="expandable${overflowClass(idx)}" data-expand="${rowId}">`;
      html += `<td data-sort-value="${escAttr(FLDesign.dateSortKey(r.date,r.time))}"><div>${receiptIdentity(r)}</div><div>${escHtml(FLDesign.date(r.date))} ${escHtml(r.time)}</div>${createdAtMeta(r)}</td>`;
      html += `<td>${uniqueProducts.map(escHtml).join(', ')}</td>`;
      const recvUnits = r.cases_received || null;
      html += `<td class="num">${recvUnits ? fmt(r.total_lbs) + ' lb &middot; ' + fmtInt(recvUnits) + ' units' : fmt(r.total_lbs) + ' lb'}</td>`;
      html += `<td>${escHtml(r.shipper_name || '\u2014')}</td>`;
      html += `<td>${escHtml(r.bol_reference || '\u2014')}</td>`;
      html += `</tr>`;
      // Detail row
      html += `<tr class="activity-detail${overflowClass(idx)}" id="${rowId}"><td colspan="5">`;
      if (r.lines && r.lines.length > 0) {
        html += '<strong>Lots:</strong><br>';
        for (const l of r.lines) {
          const uc = l.unit_count;
          const qtyStr = uc ? fmt(l.quantity_lb) + ' lb &middot; ' + fmtInt(uc) + ' units' : fmt(l.quantity_lb) + ' lb';
          html += `<span class="lot-link" data-lot="${escHtml(l.lot_code)}" data-product-id="${l.product_id || ''}">${escHtml(l.lot_code)}</span> \u2014 ${escHtml(l.product_name)}: ${qtyStr}<br>`;
        }
      }
      if (r.cases_received) html += `<br><strong>Cases:</strong> ${r.cases_received} x ${r.case_size_lb} lb`;
      if (r.notes) html += `<br><strong>Notes:</strong> ${escHtml(r.notes)}`;
      html += `</td></tr>`;
    }
    html += '</tbody>' + showMoreFooter(receipts.length, 5) + '</table></div>';
    container.innerHTML = html;
    bindExpandableRows(container);
    bindLotLinks(container);
    bindShowMore(container);
  }

  // ── Activity: Daily Entries ──
  function dailyEntriesDate() {
    const input = document.getElementById('daily-entries-date');
    if (!input.value) {
      // Default to today, plant time
      input.value = new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
    }
    return input.value;
  }

  // A direct link and an in-page shortcut describe the same plant calendar day.
  function setDailyEntriesScope(params) {
    const day = params.get('day');
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day || '')) return;
    document.getElementById('daily-entries-date').value = day;
    const mode = document.getElementById('daily-entries-mode');
    mode.value = params.get('mode') === 'entered' ? 'entered' : 'event';
    return mode;
  }

  async function refreshDailyEntries({ headers } = {}) {
    const latest = beginLoad('daily-entries-error');
    hideError('daily-entries-error');
    const container = document.getElementById('daily-entries-table');
    container.innerHTML = '<div class="loading-indicator">Loading entries...</div>';
    const day = dailyEntriesDate();
    const mode = document.getElementById('daily-entries-mode').value;
    try {
      const data = await fetchAPI('/activity/daily-entries?date=' + encodeURIComponent(day) + '&date_mode=' + encodeURIComponent(mode), { headers });
      if (!latest()) return;
      renderDailyEntries(data, container);
      markRefreshed('daily-entries-error');
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('daily-entries-error', 'Failed to load daily entries', e, refreshDailyEntries);
    }
  }

  function lateLagText(entry) {
    if (!entry.late_entry) return '';
    const when = entry.days_late === 1 ? 'next day' : entry.days_late + ' days later';
    return 'entered ' + when + ' ' + (entry.created_time || '');
  }

  function renderDailyEntries(data, container) {
    const entries = data.entries || [];
    if (entries.length === 0) {
      container.innerHTML = '<div class="loading-indicator">No entries for ' + escHtml(data.date) + '.</div>';
      return;
    }
    let html = '<div class="table-scroll"><table class="activity-table"><thead><tr><th>Entered</th><th>Type</th><th>Product</th><th>SKU</th><th class="num">Qty (lb)</th></tr></thead><tbody>';
    for (const t of entries) {
      const rowClass = t.late_entry ? ' class="late-entry"' : '';
      const lines = (t.lines && t.lines.length > 0) ? t.lines : [{}];
      let provenance = '';
      if (t.entry_backfilled === true) provenance = ' · backfilled';
      if (t.created_at_source === 'legacy_unverified') provenance = ' · legacy';
      lines.forEach((l, i) => {
        html += `<tr${rowClass}>`;
        if (i === 0) {
          html += `<td data-sort-value="${escAttr(FLDesign.dateSortKey(t.created_date,t.created_time))}" rowspan="${lines.length}"><div>${receiptIdentity(t)}</div><div>${escHtml(FLDesign.date(t.created_date) + ' ' + (t.created_time || ''))}${escHtml(provenance)}</div>`;
          if (t.late_entry) {
            html += `<div class="late-lag" title="Event date ${escAttr(t.event_date)}">${escHtml(lateLagText(t))}</div>`;
          }
          html += `</td>`;
          html += `<td rowspan="${lines.length}">${escHtml(operationalLabel(t.type))}</td>`;
        }
        html += `<td>${escHtml(l.product_name || '—')}${l.on_hold ? ` <span class="badge stock-critical" data-on-hold>ON HOLD${l.lot_code ? ' — lot ' + escHtml(l.lot_code) : ''}</span>` + FLDesign.holdWhy(l) : ''}</td>`;
        html += `<td>${escHtml(l.sku || '—')}</td>`;
        const qty = (l.quantity_lb === null || l.quantity_lb === undefined) ? null : Number(l.quantity_lb);
        html += `<td class="num">${qty === null ? '—' : (qty > 0 ? '+' : '') + fmt(qty)}</td>`;
        html += `</tr>`;
      });
    }
    html += '</tbody></table></div>';
    container.innerHTML = html;
  }

  // ── Lot Detail Panel ──
  async function openLotPanel(lotCode, productId, options = {}) {
    FLDesign.setRecord({type:'lot',name:lotCode,id:productId || null});
    const overlay = document.getElementById('lot-panel-overlay');
    const body = document.getElementById('lot-panel-body');
    const title = document.getElementById('lot-panel-title');
    overlay.classList.remove('hidden');
    title.textContent = 'Lot: ' + lotCode;
    body.innerHTML = '<div class="loading-indicator">Loading lot detail...</div>';
    try {
      let url = API_BASE + '/lot/' + encodeURIComponent(lotCode);
      if (productId) url += '?product_id=' + encodeURIComponent(productId);
      const headers = new Headers(options.headers || {});
      headers.set('X-API-Key', await FLDashboard.key());
      const res = await FL.fetchWithTimeout(url, { ...options, headers });
      if (res.status === 409) {
        // Ambiguous lot code — show disambiguation picker
        const err = await res.json();
        renderLotDisambiguation(lotCode, err.matches || [], body);
        return;
      }
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text}`);
      }
      const data = await res.json();
      renderLotPanel(data, body);
    } catch (e) {
      body.innerHTML = `<div class="error-msg">Failed to load lot: ${escHtml(e.message)}</div>`;
    }
  }

  function renderLotDisambiguation(lotCode, matches, body) {
    let html = '<div class="disambig-wrap">';
    html += `<p class="disambig-intro">Lot code <strong>${escHtml(lotCode)}</strong> matches multiple products. Select the one you want:</p>`;
    html += '<div class="disambig-list">';
    for (const m of matches) {
      html += `<button class="disambig-btn" data-product-id="${m.product_id}">`;
      html += `<strong>${escHtml(m.product_name)}</strong>`;
      if (m.source) html += ` <span class="disambig-source">(${escHtml(operationalLabel(m.source))})</span>`;
      html += '</button>';
    }
    html += '</div></div>';
    body.innerHTML = html;
    body.querySelectorAll('.disambig-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        openLotPanel(lotCode, btn.dataset.productId);
      });
    });
  }

  function fmtQtyCases(lbs, cases) {
    let s = fmtWt(lbs) + ' lb';
    if (cases != null) s += ' \u00b7 ' + fmtInt(cases) + ' units';
    return s;
  }

  function renderLotPanel(data, body) {
    let html = '<dl class="lot-info-grid">';
    html += `<dt>Lot Code</dt><dd>${escHtml(data.lot_code)}</dd>`;
    html += `<dt>Product</dt><dd>${escHtml(data.product_name)}</dd>`;
    if (data.supplier_names?.length) html += `<dt>Suppliers</dt><dd>${data.supplier_names.map(escHtml).join(' · ')}</dd>`;
    html += `<dt>Source</dt><dd>${escHtml(operationalLabel(data.entry_source))}</dd>`;
    html += `<dt>Original Qty</dt><dd>${fmtQtyCases(data.original_quantity_lbs, data.original_cases)}</dd>`;
    html += `<dt>On Hand</dt><dd>${fmtQtyCases(data.on_hand_lbs, data.on_hand_cases)}</dd>`;
    if (data.on_hold) html += '<dt>Status</dt><dd><span class="badge stock-critical" data-on-hold>ON HOLD — cannot ship until Michael releases it</span>' + FLDesign.holdWhy(data) + '</dd>';
    html += '</dl>';

    html += `<p><a class="record-link" href="${escAttr(FLDesign.traceURL(data.lot_code, data.product_id))}">Trace this lot →</a></p>`;
    html += '<h4 style="font-size:var(--fl-caption, 14px);margin-bottom:8px;">Transaction Timeline</h4>';
    if (data.timeline && data.timeline.length > 0) {
      html += '<ul class="timeline">';
      for (const t of data.timeline) {
        html += `<li class="txn-${t.type}">`;
        html += `<div class="tl-date">Occurred: ${escHtml(FLDesign.date(t.date))} ${escHtml(t.time)}</div>`;
        html += createdAtMeta(t);
        html += `<div><span class="tl-type">${escHtml(operationalLabel(t.type))}</span> <span class="tl-qty">${fmtQtyCases(t.quantity_lb, t.cases)}</span></div>`;
        let ctx = '';
        if (t.customer_name) ctx += 'Customer: ' + t.customer_name;
        if (t.shipper_name) ctx += 'Supplier: ' + t.shipper_name;
        if (t.order_reference) ctx += (ctx ? ' | ' : '') + 'SO: ' + t.order_reference;
        if (t.bol_reference) ctx += (ctx ? ' | ' : '') + (t.type==='ship'?'Shipping paper: ':'BOL: ') + t.bol_reference;
        if (t.adjust_reason) ctx += (ctx ? ' | ' : '') + 'Reason: ' + t.adjust_reason;
        if (t.notes) ctx += (ctx ? ' | ' : '') + t.notes;
        if (ctx) html += `<div class="tl-context">${escHtml(ctx)}</div>`;
        html += '</li>';
      }
      html += '</ul>';
    } else {
      html += '<div style="color:var(--text-muted);font-size:var(--fl-caption, 14px);">No transactions found.</div>';
    }
    body.innerHTML = html;
  }

  function closeLotPanel() {
    FLDesign.setRecord(null);
    document.getElementById('lot-panel-overlay').classList.add('hidden');
  }

  async function openProductPanel(productId, productName, options = {}) {
    FLDesign.setRecord({type:'product',id:productId,name:productName || 'Product'});
    const overlay = document.getElementById('lot-panel-overlay');
    const body = document.getElementById('lot-panel-body');
    const title = document.getElementById('lot-panel-title');
    overlay.classList.remove('hidden');
    title.textContent = productName;
    body.innerHTML = '<div class="loading-indicator">Loading product lots...</div>';
    try {
      const data = await fetchAPI('/product/' + productId + '/lots', options);
      let html = '<dl class="lot-info-grid">';
      html += `<dt>Product</dt><dd>${escHtml(data.product_name)}</dd>`;
      html += `<dt>Type</dt><dd>${escHtml(operationalLabel(data.product_type))}</dd>`;
      if (data.odoo_code) html += `<dt>SKU</dt><dd>${escHtml(data.odoo_code)}</dd>`;
      const totalOnHand = data.lots.reduce((sum, l) => sum + l.on_hand_lbs, 0);
      html += `<dt>Total On Hand</dt><dd>${fmt(totalOnHand)} lb</dd>`;
      html += `<dt>Lot Count</dt><dd>${data.lots.length}</dd>`;
      html += '</dl>';

      if (data.lots.length > 0) {
        const activeLots = data.lots.filter(l => l.on_hand_lbs !== 0);
        const zeroLots = data.lots.filter(l => l.on_hand_lbs === 0);

        if (activeLots.length > 0) {
          html += '<h4 style="font-size:var(--fl-caption, 14px);margin:12px 0 8px;">Active Lots</h4>';
          html += '<table style="width:100%;font-size:var(--fl-caption, 14px);border-collapse:collapse;">';
          html += '<tr style="border-bottom:1px solid var(--border);"><th style="text-align:left;padding:4px 8px;">Lot Code</th><th style="text-align:left;padding:4px 8px;">Source</th><th style="text-align:right;padding:4px 8px;">On Hand</th></tr>';
          for (const l of activeLots) {
            html += `<tr class="product-lot-row" data-lot-code="${escHtml(l.lot_code)}" data-product-id="${productId}" style="border-bottom:1px solid var(--border);cursor:pointer;">`;
            html += `<td style="padding:4px 8px;"><button type="button" class="lot-link">${escHtml(l.lot_code)}</button>${l.on_hold ? ' <span class="badge stock-critical" data-on-hold>ON HOLD</span>' + FLDesign.holdWhy(l) : ''}<a class="record-link lot-trace-link" href="${escAttr(FLDesign.traceURL(l.lot_code,productId))}">Trace →</a></td>`;
            html += `<td style="padding:4px 8px;">${escHtml(operationalLabel(l.entry_source))}</td>`;
            html += `<td style="text-align:right;padding:4px 8px;">${fmt(l.on_hand_lbs)} lb</td>`;
            html += '</tr>';
          }
          html += '</table>';
        }

        if (zeroLots.length > 0) {
          html += `<h4 style="font-size:var(--fl-caption, 14px);margin:12px 0 8px;color:var(--text-muted);">Depleted Lots (${zeroLots.length})</h4>`;
          // A1 / IMP-067: muted text on the cells, not an opacity on the table —
          // the lot links inside it are readable text and a 0.6 veil took them to 2.3:1.
          html += '<table style="width:100%;font-size:var(--fl-caption, 14px);border-collapse:collapse;color:var(--text-muted);">';
          for (const l of zeroLots) {
            html += `<tr class="product-lot-row" data-lot-code="${escHtml(l.lot_code)}" data-product-id="${productId}" style="border-bottom:1px solid var(--border);cursor:pointer;">`;
            html += `<td style="padding:4px 8px;"><button type="button" class="lot-link">${escHtml(l.lot_code)}</button>${l.on_hold ? ' <span class="badge stock-critical" data-on-hold>ON HOLD</span>' + FLDesign.holdWhy(l) : ''}<a class="record-link lot-trace-link" href="${escAttr(FLDesign.traceURL(l.lot_code,productId))}">Trace →</a></td>`;
            html += `<td style="padding:4px 8px;">${escHtml(operationalLabel(l.entry_source))}</td>`;
            html += `<td style="text-align:right;padding:4px 8px;">0 lb</td>`;
            html += '</tr>';
          }
          html += '</table>';

        }
      } else {
        html += '<div style="color:var(--text-muted);font-size:var(--fl-caption, 14px);margin-top:8px;">No lots found for this product.</div>';
      }

      body.innerHTML = html;

      // Bind lot clicks within product panel
      body.querySelectorAll('.product-lot-row').forEach(row => {
        row.addEventListener('click', (event) => {
          if(event.target.closest('a'))return;
          openLotPanel(row.dataset.lotCode, row.dataset.productId);
        });
      });
    } catch (e) {
      body.innerHTML = `<div class="error-msg">Failed to load product: ${escHtml(e.message)}</div>`;
    }
  }

  function openSearchRecord(record, options = {}) {
    if (record.type === 'product') { openProductPanel(record.id, record.name, options); document.getElementById('lot-panel-close').focus(); }
    else if (record.type === 'lot') { openLotPanel(record.name, record.id, options); document.getElementById('lot-panel-close').focus(); }
    else if (record.type === 'order') {
      const detail = document.getElementById('order-detail-view');
      if (globalThis.FLLayout?.work?.dirty(detail)) {
        if (Number(record.id) === state.currentOrderDetail?.order_id) return activateTab('orders', options);
        if (!FLLayout.work.mayLeave(detail)) return;
      }
      activateTab('orders', options);
      openOrderDetail(Number(record.id), options);
    }
    else if (record.type === 'customer') {
      const list = document.getElementById('orders-list-view');
      if (globalThis.FLLayout?.work?.mayLeave(list) === false) return;
      activateTab('orders', options);
      document.getElementById('orders-customer-search').value = record.name;
      ordersSearchChanged();
    }
  }

  // ── Binding Helpers ──
  function bindCollapsibles(container) {
    container.querySelectorAll('.collapsible-header').forEach(header => {
      header.addEventListener('click', () => {
        togglePanel(header.dataset.panel);
      });
    });
  }

  function lotHistoryLink(productId, name) {
    if (!productId) return '';
    return `<a class="lot-history-action" href="lot-history.html?product_id=${encodeURIComponent(productId)}" aria-label="Lot history for ${escAttr(name)}">Lot history</a>`;
  }

  function bindExpandableRows(container) {
    container.querySelectorAll('tr.expandable').forEach(row => {
      row.addEventListener('click', event => {
        if (event.target.closest('a, button, input, select')) return;
        const targetId = row.dataset.expand;
        const tbody = document.getElementById(targetId);
        if (tbody) {
          tbody.classList.toggle('visible');
        } else {
          // activity detail rows
          const detailRow = container.querySelector(`#${targetId}`);
          if (detailRow) detailRow.classList.toggle('visible');
        }
      });
    });
  }

  function bindLotLinks(container) {
    container.querySelectorAll('.lot-link[data-lot]').forEach(link => {
      link.addEventListener('click', (e) => {
        e.stopPropagation();
        openLotPanel(link.dataset.lot, link.dataset.productId);
      });
    });
  }

  // ── Notes / To-Dos / Reminders ──

  // Notes sub-state
  state.notesFilter = 'all';   // 'all' | 'note' | 'todo' | 'reminder'
  state.notesShowDone = false;
  state.notesData = [];
  state.notesLoaded = false;
  state.editingNoteId = null;

  async function refreshNotes({ headers } = {}) {
    const latest = beginLoad('notes-error');
    hideError('notes-error');
    const container = document.getElementById('notes-list');
    container.innerHTML = '<div class="loading-indicator">Loading notes...</div>';
    try {
      let url = '/notes';
      const params = [];
      const scope = state.notesFilter;
      if (state.notesFilter !== 'all') params.push('category=' + state.notesFilter);
      if (!state.notesShowDone) params.push('status=open');
      if (params.length) url += '?' + params.join('&');
      // The list needs the dashboard key (or the signed-in session, which
      // fetch-timeout.js swaps in), the same as the Notes writes.
      const data = await fetchAPI(url, { headers: { 'X-API-Key': await FLDashboard.key(), ...(headers || {}) } });
      if (!latest()) return;
      state.notesData = data.notes || [];
      state.notesScope = scope;
      state.notesLoaded = true;
      markRefreshed('notes-error', scope === 'all' || scope === 'todo');
      renderNotes(container);
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('notes-error', 'Failed to load notes', e, refreshNotes);
    }
  }

  function renderNotes(container) {
    renderAttentionStrip();

    const notes = state.notesData;
    if (notes.length === 0) {
      container.innerHTML = `<div class="notes-empty">

        No ${state.notesFilter === 'all' ? 'items' : state.notesFilter + 's'} yet. Select <strong>New Note…</strong> to create one.
      </div>`;
      return;
    }

    const todayStr = new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' });

    let html = '';
    for (const n of notes) {
      const isDone = n.status === 'done' || n.status === 'dismissed';
      const classes = ['note-card'];
      if (isDone) classes.push('done');
      if (n.priority !== 'normal') classes.push('priority-' + n.priority);

      html += `<div class="${classes.join(' ')}" data-id="${n.id}">`;

      // Checkbox
      // Wrapped in a label so the 44px hit region (T4) is the label, not a
      // grown checkbox; the label carries the invisible ::before extension.
      html += `<label class="check-hit"><input type="checkbox" class="note-checkbox" data-id="${n.id}" aria-label="Mark ${escAttr(n.title)} ${isDone ? 'not done' : 'done'}" ${isDone ? 'checked' : ''}></label>`;

      // Content
      html += '<div class="note-content">';
      html += '<div class="note-title-row">';
      html += `<span class="note-title">${escHtml(n.title)}</span>`;
      html += `<span class="note-cat-badge cat-${n.category}">${{note:'Note',todo:'To-Do',reminder:'Reminder'}[n.category] || escHtml(n.category)}</span>`;
      if (n.priority === 'high') html += '<span class="note-priority-badge p-high">High</span>';
      if (n.priority === 'low') html += '<span class="note-priority-badge p-low">Low</span>';
      html += '</div>';

      if (n.body && n.body.trim()) {
        html += `<p class="note-preview">${escHtml(n.body.slice(0, 140))}${n.body.length > 140 ? "…" : ""}</p><details class="record-details"><summary>Read note</summary><div class="note-body">${escHtml(n.body)}</div></details>`;
      }

      // Meta row
      const meta = [];
      if (n.due_date) {
        const overdue = !isDone && n.due_date < todayStr;
        meta.push(`<span class="note-due ${overdue ? 'overdue' : ''}">Due: ${escHtml(FLDesign.date(n.due_date))}</span>`);
      }
      if (n.entity_type && n.entity_id) {
        meta.push(`<span class="note-entity">${escHtml(operationalLabel(n.entity_type))}: ${escHtml(n.entity_id)}</span>`);
      }
      if (n.created_at) {
        meta.push(`<span>Created: ${escHtml(FLDesign.time(n.created_at))}</span>`);
      }
      if (meta.length) {
        html += `<div class="note-meta">${meta.join('')}</div>`;
      }
      html += '</div>'; // .note-content

      // Actions
      html += '<div class="note-actions">';
      html += `<button class="note-action-btn edit" data-id="${n.id}" title="Edit note" aria-label="Edit note: ${escAttr(n.title)}">Edit</button>`;
      html += `<button class="note-action-btn delete" data-id="${n.id}" title="Delete note" aria-label="Delete note: ${escAttr(n.title)}">Delete</button>`;
      html += '</div>';

      html += '</div>'; // .note-card
    }
    container.innerHTML = html;
    FLDesign.filterCards(document.getElementById('notes-search'), '.note-card');

    // Bind checkbox toggles
    container.querySelectorAll('.note-checkbox').forEach(cb => {
      cb.addEventListener('change', async () => {
        if (cb.disabled) return;
        const id = cb.dataset.id;
        const commit = beginRowCommit(cb);
        try {
          await FL.fetchWithTimeout(API_BASE + '/notes/' + id + '/toggle', {
            method: 'PUT',
            headers: { 'X-API-Key': await FLDashboard.key() },
          });
          refreshNotes();
        } catch (err) {
          showError('notes-error', 'Toggle failed: ' + err.message);
        } finally {
          endRowCommit(commit);
        }
      });
    });

    // Bind edit buttons
    container.querySelectorAll('.note-action-btn.edit').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const id = Number(btn.dataset.id);
        const note = state.notesData.find(n => n.id === id);
        if (note) openNoteModal(note);
      });
    });

    // Bind delete buttons
    container.querySelectorAll('.note-action-btn.delete').forEach(btn => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const id = btn.dataset.id;
        if (!confirm('Delete this item?')) return;
        try {
          await FL.fetchWithTimeout(API_BASE + '/notes/' + id, {
            method: 'DELETE',
            headers: { 'X-API-Key': await FLDashboard.key() },
          });
          refreshNotes();
        } catch (err) {
          showError('notes-error', 'Delete failed: ' + err.message);
        }
      });
    });
  }

  function openNoteModal(note) {
    state.editingNoteId = note ? note.id : null;
    const title = document.getElementById('note-modal-title');
    title.textContent = note ? 'Edit ' + ({note:'Note',todo:'To-Do',reminder:'Reminder'}[note.category] || 'Note') : 'New Note';
    document.getElementById('note-save-btn').textContent = note ? 'Save Changes' : 'Create Note';

    // Populate fields
    const catRadios = document.querySelectorAll('input[name="note-cat"]');
    catRadios.forEach(r => { r.checked = r.value === (note ? note.category : 'note'); });

    document.getElementById('note-title').value = note ? (note.title || '') : '';
    document.getElementById('note-body').value = note ? (note.body || '') : '';
    document.getElementById('note-priority').value = note ? (note.priority || 'normal') : 'normal';
    document.getElementById('note-due').value = note ? (note.due_date || '') : '';
    document.getElementById('note-entity-type').value = note ? (note.entity_type || '') : '';
    document.getElementById('note-entity-id').value = note ? (note.entity_id || '') : '';

    resetNoteReference(note);
    document.getElementById('note-modal-overlay').classList.remove('hidden');
  }

  function closeNoteModal() {
    globalThis.FLLayout?.work?.saved(document.getElementById('note-modal-overlay'));
    document.getElementById('note-modal-overlay').classList.add('hidden');
    state.editingNoteId = null;
  }

  let noteReference = null;
  let noteReferenceGeneration = 0;
  function resetNoteReference(note) {
    noteReferenceGeneration++;
    noteReference=note?.entity_type && note?.entity_id ? {type:note.entity_type,value:note.entity_id} : null;
    document.getElementById('note-reference-results').replaceChildren();
    document.getElementById('note-reference-status').textContent=noteReference ? 'Existing reference retained. Search and select to change it.' : 'Choose an existing record. This is a note reference, not a change to that record.';
    document.getElementById('note-entity-id').disabled=!document.getElementById('note-entity-type').value;
  }
  function validateNoteReference() {
    const type=document.getElementById('note-entity-type').value,value=document.getElementById('note-entity-id').value.trim();
    if(noteReference?.type===type && noteReference.value===value)return true;
    document.getElementById('note-reference-status').textContent='Select a matching existing record, or choose None to leave the note unpinned.';
    document.getElementById('note-entity-id').focus();return false;
  }
  function initNoteReference() {
    const input=document.getElementById('note-entity-id'),type=document.getElementById('note-entity-type'),results=document.getElementById('note-reference-results'),status=document.getElementById('note-reference-status');
    let timer;
    type.addEventListener('change',()=>{input.value='';resetNoteReference(null);});
    input.addEventListener('input',()=>{
      noteReference=null;const generation=++noteReferenceGeneration;clearTimeout(timer);results.replaceChildren();
      const query=input.value.trim();if(query.length<2){status.textContent='Enter at least two characters, then choose a matching record.';return;}
      status.textContent='Searching…';
      timer=setTimeout(async()=>{try{
        const kind=type.value;
        const data=kind==='supplier'?await fetchSalesAPI('/suppliers?q='+encodeURIComponent(query)):await fetchAPI('/search?q='+encodeURIComponent(query));
        if(generation!==noteReferenceGeneration)return;
        const options=kind==='supplier'?(data.suppliers||[]).map(s=>({value:s.name,label:s.name+' — supplier #'+s.id})):
          kind==='product'?(data.products||[]).map(p=>({value:String(p.product_id),label:p.name+' — product #'+p.product_id})):
          kind==='lot'?(data.lots||[]).map(l=>({value:l.lot_code+' — '+l.product_name+' (#'+l.product_id+')',label:l.lot_code+' — '+l.product_name+' (#'+l.product_id+')'})):
          (data.customers||[]).map(c=>({value:c.name,label:c.name}));
        options.forEach(o=>{const b=document.createElement('button');b.type='button';b.className='reference-choice';b.textContent=o.label;b.addEventListener('click',()=>{input.value=o.value;noteReference={type:kind,value:o.value};noteReferenceGeneration++;results.replaceChildren();status.textContent='Selected: '+o.label;input.focus();});results.append(b);});
        status.textContent=options.length?'Choose one of '+options.length+' matching records.':'No matching records. Change the search or choose None.';
      }catch(e){if(generation===noteReferenceGeneration)status.textContent=e.accessUnavailable?e.message:'Search unavailable. Edit the search to retry; no reference selected.';}},250);
    });
    document.querySelectorAll('input[name="note-cat"]').forEach(r=>r.addEventListener('change',()=>{const label={note:'Note',todo:'To-Do',reminder:'Reminder'}[r.value];document.getElementById('note-modal-title').textContent=(state.editingNoteId?'Edit ':'New ')+label;document.getElementById('note-save-btn').textContent=state.editingNoteId?'Save Changes':'Create '+label;}));
  }
  function initSupplierFilter() {
    const input=document.getElementById('er-supplier-filter'),select=document.getElementById('er-supplier');
    input.addEventListener('input',()=>{
      const selected=select.value,q=input.value.trim().toLowerCase();
      select.replaceChildren(new Option('— select supplier —',''));
      state.erSuppliers.filter(s=>s.name===selected || (s.name+' '+s.id).toLowerCase().includes(q)).forEach(s=>select.add(new Option(s.name+' — #'+s.id,s.name)));
      select.value=selected;document.getElementById('er-supplier-count').textContent=(select.options.length-1)+' suppliers shown. Select the exact name and ID.';
    });
  }

  async function saveNote() {
    const saveBtn = document.getElementById('note-save-btn');
    // Guard the whole handler, not just the request: the early returns below
    // must not leave the button disabled (IMP-004).
    if (saveBtn && saveBtn.disabled) return;
    const category = document.querySelector('input[name="note-cat"]:checked').value;
    const title = document.getElementById('note-title').value.trim();
    if (!title) {
      alert('Title is required');
      return;
    }

    const body = document.getElementById('note-body').value.trim();
    const priority = document.getElementById('note-priority').value;
    const due_date = document.getElementById('note-due').value || null;
    const entity_type = document.getElementById('note-entity-type').value || null;
    const entity_id = document.getElementById('note-entity-id').value.trim() || null;
    if (entity_type && (!entity_id || !validateNoteReference())) return;

    const payload = { title, body, priority, due_date, entity_type, entity_id };

    const prevSave = beginSubmit(saveBtn, 'Saving\u2026');
    try {
      let response;
      if (state.editingNoteId) {
        // Update
        response = await FL.fetchWithTimeout(API_BASE + '/notes/' + state.editingNoteId, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json', 'X-API-Key': await FLDashboard.key() },
          body: JSON.stringify(payload),
        });
      } else {
        // Create
        payload.category = category;
        response = await FL.fetchWithTimeout(API_BASE + '/notes', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-API-Key': await FLDashboard.key() },
          body: JSON.stringify(payload),
        });
      }
      if (globalThis.FLLayout && !response.ok) throw new Error('HTTP ' + response.status);
      closeNoteModal();
      refreshNotes();
    } catch (err) {
      alert('Save failed: ' + err.message);
    } finally {
      endSubmit(saveBtn, prevSave);
    }
  }

  function initNotes() {
    // Filter buttons
    document.querySelectorAll('.notes-filter-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        state.notesFilter = btn.dataset.cat;
        document.querySelectorAll('.notes-filter-btn').forEach(b => b.classList.toggle('active', b.dataset.cat === state.notesFilter));
        refreshNotes();
      });
    });

    // Show-done toggle
    document.getElementById('notes-show-done').addEventListener('change', (e) => {
      state.notesShowDone = e.target.checked;
      refreshNotes();
    });

    // Add button
    document.getElementById('notes-add-btn').addEventListener('click', () => openNoteModal(null));

    // Modal close
    document.getElementById('note-modal-close').addEventListener('click', closeNoteModal);
    document.getElementById('note-cancel-btn').addEventListener('click', closeNoteModal);
    document.getElementById('note-modal-overlay').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) closeNoteModal();
    });

    // Save
    document.getElementById('note-save-btn').addEventListener('click', saveNote);
  }

  // ── Sales Orders ──

  const SALES_API_BASE = 'https://fastapi-production-b73a.up.railway.app';
  const ALLOCATION_INVENTORY_LIMIT = 500;

  // Orders sub-state
  state.ordersData = [];
  state.orderReadyWrites = new Set();
  state.orderReadyFlags = new Map();
  state.ordersLoaded = false;
  state.ordersScrollTop = 0;
  state.currentOrderDetail = null;
  state.currentOrderAllocations = null;
  state.orderDetailEditMode = false;
  state.orderEditSaving = false;
  state.allocationInventory = null;
  state.allocationInventoryMayBeIncomplete = false;
  state.allocationInventoryPromise = null;
  state.allocationCountdownTimer = null;

  // FL.fetchWithTimeout stops counting when the answer starts. This limits reading the
  // rest of it, so an answer that freezes halfway ends as a failed load.
  function bodyInTime(body, ms) {
    if (!ms) return body;
    let timer;
    const late = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('The answer stopped partway')), ms); });
    return Promise.race([body, late]).finally(() => clearTimeout(timer));
  }

  async function fetchSalesAPI(path, { bodyTimeoutMs, ...options } = {}) {
    const headers = { 'X-API-Key': await FLDashboard.key(), ...(options.headers || {}) };
    const res = await FL.fetchWithTimeout(SALES_API_BASE + path, { ...options, headers });
    if (!res.ok) {
      const body = await bodyInTime(res.text(), bodyTimeoutMs);
      const error = new Error(res.status >= 500 ? "Couldn’t reach the ledger. Please try again." : res.status === 403 ? (['GET','HEAD'].includes((options.method||'GET').toUpperCase())?FLDashboard.accessMessage():"You don’t have permission to make this change.") : res.status === 404 ? "This record could not be found. Refresh and try again." : "This change could not be saved. Check the details and try again.");
      error.status = res.status;
      try { error.payload = JSON.parse(body); } catch (_) { error.payload = null; }
      error.detail = error.payload?.detail || error.payload;
      throw error;
    }
    return bodyInTime(res.json(), bodyTimeoutMs);
  }

  function apiErrorDetail(error) {
    const payload = error && error.payload;
    if (!payload || typeof payload !== 'object') return null;
    if (payload.detail && typeof payload.detail === 'object') return payload.detail;
    return payload;
  }

  function formatDateShort(dateStr) {
    if (!dateStr) return '—';
    const parts = dateStr.split('-');
    if (parts.length !== 3) return dateStr;
    return FLDesign.date(dateStr);
  }

  function getLocalDateFromISO(dateStr) {
    if (!dateStr) return null;
    const parts = dateStr.split('-').map(Number);
    if (parts.length !== 3 || parts.some(Number.isNaN)) return null;
    return new Date(parts[0], parts[1] - 1, parts[2]);
  }

  // IMP-072 (FEEDBACK-011): when the date is overdue the weekday line carries
  // the fact in two non-colour forms as well as the red — a warning glyph
  // (shown at phone width by dashboard.css) and visually-hidden "overdue" text
  // that reads at every width. The caller still puts .date-overdue on the cell.
  function formatShipByDate(dateStr, overdue) {
    const formattedDate = formatDateShort(dateStr);
    const localDate = getLocalDateFromISO(dateStr);
    if (!localDate) return escHtml(formattedDate);
    const weekday = localDate.toLocaleDateString(undefined, { weekday: 'short' });
    const flag = overdue
      ? '<svg class="ship-by-flag" aria-hidden="true" focusable="false"><use href="#i-alert"></use></svg>'
      : '';
    const hidden = overdue ? '<span class="sr-only">, overdue</span>' : '';
    return `<span class="ship-by-date">${escHtml(formattedDate)}</span><span class="ship-by-weekday">${flag}${escHtml(weekday)}${hidden}</span>`;
  }

  function formatReadyTime(value) {
    if (!value) return '';
    const d = new Date(value);
    if (Number.isNaN(d.getTime())) return String(value);
    return d.toLocaleTimeString('en-US', {
      hour: 'numeric',
      minute: '2-digit',
      timeZone: 'America/New_York', timeZoneName: 'short'
    });
  }

  function getFilteredOrders() {
    return state.ordersData.filter(order => {
      // The server already picked exactly the orders behind the orders to check before shipping count.
      if (['all', 'dispatch_review'].includes(state.ordersTab)) return true;
      if (order.state !== (['closed', 'cancelled'].includes(state.ordersTab) ? state.ordersTab : 'open')) return false;
      // Card B27: a fully shipped order stays state 'open' until someone closes it, but its one status
      // reads Shipped: it belongs on Shipped only.
      if (['open', 'ready_to_ship'].includes(state.ordersTab) && !SOList.workLeft(order)) return false;
      if (state.ordersTab === 'ready_to_ship' && !SOList.isReady(order)) return false;
      if (state.ordersTab === 'shipped' && SOList.workLeft(order)) return false;
      if (globalThis.FLLayout && state.ordersTab === 'overdue') return order.overdue === true;
      if (state.ordersTab === 'overdue' && !(order.requested_ship_date < plantToday() && order.fulfillment !== 'shipped' && !order.nothing_to_ship)) return false;
      return true;
    });
  }

  function csvField(value) {
    const text = value == null ? '' : String(value);
    return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
  }

  function csvDate(dateValue) {
    if (!dateValue) return '';
    const isoMatch = String(dateValue).match(/^(\d{4}-\d{2}-\d{2})/);
    if (isoMatch) return isoMatch[1];
    const date = new Date(dateValue);
    if (Number.isNaN(date.getTime())) return '';
    return date.toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
  }

  function getExportLineQuantity(line) {
    if (line.unit_count != null) return line.unit_count;
    return Number(line.quantity_lb) || 0;
  }

  async function loadOrderDetails(orders) {
    const details = new Array(orders.length);
    let nextIndex = 0;
    const workerCount = Math.min(6, orders.length);

    async function loadNext() {
      while (nextIndex < orders.length) {
        const index = nextIndex++;
        const orderId = orders[index].order_id;
        let detail = state.orderLinesCache[orderId];
        if (!detail) {
          detail = await fetchSalesAPI('/sales/orders/' + orderId);
          state.orderLinesCache[orderId] = detail;
        }
        details[index] = detail;
      }
    }

    await Promise.all(Array.from({ length: workerCount }, loadNext));
    return details;
  }

  async function exportOrdersCsv() {
    const button = document.getElementById('orders-export-btn');
    const orders = getFilteredOrders();
    const originalText = button.textContent;
    button.textContent = 'Exporting...';
    button.classList.add('loading');
    button.disabled = true;
    hideError('orders-error');

    try {
      const details = await loadOrderDetails(orders);
      const rows = [['order_id', 'customer', 'sku', 'product_name', 'qty', 'uom', 'due_date', 'notes']];

      details.forEach((detail, index) => {
        const summary = orders[index];
        for (const line of (detail.lines || [])) {
          const sku = line.sku || line.code || '';
          if (line.is_non_weight || line.is_service || line.no_production || !String(sku).trim()) continue;
          rows.push([
            detail.order_number || summary.order_number || '',
            detail.customer || summary.customer || '',
            sku,
            line.product || line.name || line.description || '',
            getExportLineQuantity(line),
            line.uom || (line.is_non_weight ? 'units' : 'lb'),
            csvDate(detail.requested_ship_date || summary.requested_ship_date),
            line.notes || line.note || ''
          ]);
        }
      });

      const csv = rows.map(row => row.map(csvField).join(',')).join('\r\n') + '\r\n';
      const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'cns_open_orders_' + new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' }) + '.csv';
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (e) {
      showError('orders-error', e.accessUnavailable?e.message:'Couldn’t export sales orders. Please try again.');
    } finally {
      button.textContent = originalText;
      button.classList.remove('loading');
      button.disabled = false;
    }
  }

  async function exportOrdersMatrix() {
    const button = document.getElementById('orders-matrix-export-btn');
    const originalText = button.textContent;
    button.textContent = 'Exporting...';
    button.classList.add('loading');
    button.disabled = true;
    hideError('orders-error');

    try {
      const response = await FL.fetchWithTimeout(SALES_API_BASE + '/export/orders-matrix.xlsx', {
        headers: { 'X-API-Key': await FLDashboard.key() }
      });
      if (!response.ok) {
        const body = await response.text();
        throw new Error(`HTTP ${response.status}: ${body}`);
      }
      const blob = await response.blob();
      const disposition = response.headers.get('Content-Disposition') || '';
      const filenameMatch = disposition.match(/filename="?([^";]+)"?/i);
      const filename = filenameMatch
        ? filenameMatch[1]
        : 'CNS_Open_Orders_Matrix_' + new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' }) + '.xlsx';
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (e) {
      showError('orders-error', e.accessUnavailable?e.message:'Couldn’t export the orders matrix. Please try again.');
    } finally {
      button.textContent = originalText;
      button.classList.remove('loading');
      button.disabled = false;
    }
  }

  // "Enough stock" / "Short" follows the ledger by itself: the list reloads every two minutes and when
  // the window comes back, unless someone is reading or typing in it. A failed reload keeps the list.
  // Someone is in the list: focus in it, an order opened, an explanation open, or a Ready tick being saved.
  function ordersListInUse() {
    const list = document.getElementById('orders-list-view');
    return Boolean(globalThis.FLLayout?.work?.dirty(list) || state.orderReadyWrites.size || list?.contains(document.activeElement) || list?.querySelector('.order-lines-row:not(.hidden), .so-explanation:not([hidden])'));
  }

  function refreshOrdersQuietly() {
    const list = document.getElementById('orders-list-view');
    if (document.hidden || !state.ordersLoaded || !list || !list.offsetParent || ordersListInUse()) return;
    // Never replace a load already running: this one may be dropped, and then neither would count.
    if (state.loads?.['orders-error']?.pending) return;
    refreshOrders({ ...BACKGROUND_READ, quiet: true });
  }

  async function refreshOrders({ headers, quiet = false } = {}) {
    const latest = beginLoad('orders-error'), writes = state.orderReadyWriteCount || 0;
    hideError('orders-error');
    const container = document.getElementById('orders-table-container');
    container.setAttribute('aria-busy', 'true');
    if (!state.ordersLoaded) container.innerHTML = '<div class="loading-indicator">Loading sales orders…</div>';
    const params = new URLSearchParams({ limit: '200' });
    const dispatchReview = state.ordersTab === 'dispatch_review';
    if (dispatchReview) params.set('dispatch_review', 'true');
    else if (state.ordersTab !== 'all') params.set('state', ['closed', 'cancelled'].includes(state.ordersTab) ? state.ordersTab : 'open');
    if (state.ordersTab === 'overdue') {
      params.set('overdue_only', 'true');
      if (globalThis.FLLayout) params.set('complete_overdue', 'true');
    }
    for (const [name, value] of Object.entries(ordersFilters())) if (value) params.set(name, value);
    const scope = state.ordersTab + ':' + params;
    if (scope !== state.ordersScope) {
      state.ordersScope = scope;
      state.ordersLoaded = false;
      state.ordersData = [];
      SOList.closeExplanation();
      container.innerHTML = '<div class="loading-indicator">Loading sales orders…</div>';
    }
    try {
      const [data, counts] = await Promise.all([fetchSalesAPI('/sales/orders?' + params, { headers, bodyTimeoutMs: 15000 }), fetchSalesAPI('/sales/orders/counts', { headers, bodyTimeoutMs: 15000 })]);
      if (!latest()) return;
      // A reload nobody asked for is dropped when the list came into use, or a tick was saved, while it loaded.
      if (quiet && (ordersListInUse() || writes !== (state.orderReadyWriteCount || 0))) { finishLoad('orders-error'); return; }
      // A server that does not know this filter would answer with its ordinary list.
      if (dispatchReview && data.dispatch_review !== true) throw new Error('Orders to check before shipping unavailable');
      // Card B11: FL says whether Ready comes from the pallets (migration 130); each row draws from it.
      state.readyFromPallets = Boolean(data.ready_from_pallets);
      state.ordersData = (data.orders || []).map(order => ({ ...order, ready_from_pallets: state.readyFromPallets, readyInFlight: state.orderReadyWrites.has(String(order.order_id)) }));
      state.ordersCounts = counts;
      // The two reads can straddle a shipment. Prefer the complete, unfiltered
      // rows in front of the operator over a count taken a moment earlier.
      if (globalThis.FLLayout && state.ordersTab === 'overdue' && !Object.values(ordersFilters()).some(Boolean)) {
        state.ordersCounts.overdue = getFilteredOrders().length;
      }
      state.ordersLoaded = true;
      markRefreshed('orders-error');
      // The whole dispatch list is the newest count there is, so the count always equals the rows.
      if (dispatchReview && !Object.values(ordersFilters()).some(Boolean)) {
        beginLoad('dispatchAttention');
        state.dispatchAttention = state.ordersData.length;
        markRefreshed('dispatchAttention');
      }
      state.orderLinesCache = {};
      rememberOrderProducts();
      updateOrdersTabs();
      updateShipByCalendarIndicators();
      renderOrdersList();
      renderAttentionStrip();
    } catch (e) {
      if (!latest()) return;
      setRefreshFailed('orders-error', true);
      if (quiet) return;
      container.innerHTML = '';
      state.ordersData = [];
      state.ordersLoaded = false;
      if(e.accessUnavailable)showLoadError('orders-error','',e,refreshOrders);else showError('orders-error', 'Couldn’t load sales orders. Please try Refresh.');
    } finally {
      if (latest()) container.removeAttribute('aria-busy');
    }
  }

  // One search box over customer, product, order number and customer PO, plus the filters (B50).
  function ordersFilters() {
    const value = id => document.getElementById(id).value.trim();
    return { search: value('orders-customer-search'), product: value('orders-product-filter'), date_from: value('orders-date-from'), date_to: value('orders-date-to') };
  }

  // Typing in the search box looks through every order, shipped, closed and cancelled too;
  // choosing a tab afterwards narrows it. An empty box goes back to the tab from before.
  function ordersSearchChanged() {
    const searching = Boolean(ordersFilters().search);
    if (searching && !state.ordersSearching) { state.ordersTabBefore = state.ordersTab; state.ordersTab = 'all'; }
    if (!searching && state.ordersSearching && state.ordersTab === 'all') state.ordersTab = state.ordersTabBefore || 'open';
    state.ordersSearching = searching;
    selectOrdersTab(state.ordersTab);
  }

  // A tab chosen before the typing settled keeps its choice and takes the typed search with it.
  // "All orders" exists only while searching: with the search emptied it goes back to the tab from before.
  function ordersTabClicked(tab) {
    const searching = Boolean(ordersFilters().search);
    if (searching && !state.ordersSearching) state.ordersTabBefore = state.ordersTab;
    state.ordersSearching = searching;
    selectOrdersTab(tab === 'all' && !searching ? state.ordersTabBefore || 'open' : tab);
  }

  function clearOrdersFilters() {
    for (const id of ['orders-customer-search', 'orders-product-filter', 'orders-date-from', 'orders-date-to']) document.getElementById(id).value = '';
    if (state.ordersTab === 'all') state.ordersTab = state.ordersTabBefore || 'open';
    state.ordersSearching = false;
  }

  function rememberOrderProducts() {
    state.orderProducts ||= new Set();
    const before = state.orderProducts.size;
    for (const order of state.ordersData) for (const line of order.pallet_lines || []) if (line.product && !line.is_non_weight) state.orderProducts.add(line.product);
    if (state.orderProducts.size === before) return;
    document.getElementById('orders-product-options').innerHTML = [...state.orderProducts].sort().map(name => `<option value="${escAttr(name)}"></option>`).join('');
  }

  function updateOrdersTabs() {
    document.getElementById('so-tab-all').hidden = !state.ordersSearching;
    const dispatchReview = state.ordersTab === 'dispatch_review';
    document.getElementById('so-tab-dispatch_review').hidden = !dispatchReview;
    document.getElementById('orders-dispatch-note').hidden = !dispatchReview;
    document.getElementById('orders-clear-filters').classList.toggle('hidden', !Object.values(ordersFilters()).some(Boolean));
    document.querySelectorAll('[data-orders-tab]').forEach(button => {
      const selected = button.dataset.ordersTab === state.ordersTab;
      button.setAttribute('aria-selected', String(selected));
      button.tabIndex = selected ? 0 : -1;
      const count = button.dataset.ordersTab === 'dispatch_review' ? attnDispatchBlocked() : state.ordersCounts?.[button.dataset.ordersTab];
      button.querySelector('.so-tab-count').textContent = count == null ? '' : SOList.number(count);
    });
    document.getElementById('section-orders').setAttribute('aria-labelledby', 'so-tab-' + state.ordersTab);
  }

  function selectOrdersTab(tab) {
    state.ordersTab = tab;
    updateOrdersTabs();
    SOList.closeExplanation();
    refreshOrders();
  }

  function updateShipByCalendarIndicators() {
    const counts = {};
    for (const order of state.ordersData) {
      // Card B27: only orders with work left; an open order that is fully shipped reads Shipped and has no dot.
      if (!order.requested_ship_date || !SOList.workLeft(order)) continue;
      counts[order.requested_ship_date] = (counts[order.requested_ship_date] || 0) + 1;
    }
    window.dispatchEvent(new CustomEvent('factory-ledger:ship-dates', { detail: { counts } }));
  }

  function renderOrdersList() {
    SOList.closeExplanation();
    const container = document.getElementById('orders-table-container');
    const orders = getFilteredOrders();
    document.getElementById('orders-table-tools').replaceChildren();
    const cap = state.ordersTab !== 'dispatch_review' && !(globalThis.FLLayout && state.ordersTab === 'overdue') && state.ordersData.length >= 200;
    const refined = Object.values(ordersFilters()).some(Boolean);
    const summary = cap ? `Showing ${SOList.number(orders.length)} from the first 200 loaded orders. Search or filter to find more; tab counts include all orders.` : refined ? `Showing ${SOList.number(orders.length)} matching orders. Tab counts include all orders.` : '';
    document.getElementById('orders-refinement-summary').textContent = summary;
    if (!orders.length) {
      container.innerHTML = '<div class="orders-empty">No orders match this view.</div>';
      return;
    }
    let html = `<div class="table-scroll"><table class="orders-table so-list-table${['all', 'dispatch_review'].includes(state.ordersTab) ? ' so-mixed' : ''}"><thead><tr>`;
    html += '<th class="order-ready-col">Ready to ship</th><th>Order</th><th>Customer</th><th>Ship by</th><th>Status</th><th>Health</th><th class="num">Left to ship</th><th class="num">Pallets</th></tr></thead><tbody>';
    for (const order of orders) {
      html += SOList.row(order);
      html += `<tr id="order-lines-${order.order_id}" class="order-lines-row hidden" data-order-id="${order.order_id}"><td colspan="8"><div class="order-lines-content"></div></td></tr>`;
    }
    container.innerHTML = html + '</tbody></table></div>';
    // The identifier explains the record; the expansion has an explicit detail link.
    bindOrderExpandToggles(container);
    bindOrderReadyToggles(container);
    SOList.bindExplanations(container);
  }

  function renderOrderLinesContent(order) {
    const summary = state.ordersData.find(o => String(o.order_id) === String(order.order_id)) || order;
    const open = summary.state === 'open';
    let html = `<div class="so-row-actions"><button type="button" class="btn-sm so-open-detail" data-order-id="${order.order_id}">Open order details</button>`;
    if (summary.source_document_id) html += `<button type="button" class="btn-sm so-source-document" data-doc-id="${summary.source_document_id}">View customer PO</button>`;
    for (const action of (open ? ['close', 'cancel'] : ['reopen']).filter(orderExitGrant)) html += `<button type="button" class="btn-sm so-exit-action" data-action="${action}" data-order-id="${order.order_id}">${action[0].toUpperCase() + action.slice(1)} order</button>`;
    // Only orders the cancel rules accept today: open and nothing shipped.
    if (open && summary.fulfillment === 'unshipped' && orderExitGrant('cancel')) html += `<button type="button" class="btn-sm so-exit-action" data-action="cancel_duplicate" data-order-id="${order.order_id}">Cancel as duplicate</button>`;
    html += '</div>';
    if (SOList.workLeft(summary)) html += `<div class="order-ready-drawer"><label for="ready-note-${order.order_id}">Ready to ship note</label><div class="order-ready-note-row"><input id="ready-note-${order.order_id}" type="text" class="order-ready-note-input" data-order-id="${order.order_id}" value="${escAttr(summary.note || '')}" placeholder="Optional note for the floor"><button type="button" class="btn-sm order-ready-note-save" data-order-id="${order.order_id}">Save note</button></div></div>`;
    const lines = order.lines || [];
    if (!lines.length) return html + '<div class="order-lines-empty">No line items on this order.</div>';
    html += '<div class="so-lines-scroll"><table class="order-lines-table"><thead><tr><th>SKU</th><th>Product</th><th class="num">Ordered</th><th class="num">Left to ship</th></tr></thead><tbody>';
    for (const line of lines) {
      const unit = line.is_non_weight || line.is_service ? 'units' : 'lb';
      const remaining = line.readiness?.remaining_lb ?? line.remaining_lb;
      html += `<tr><td>${escHtml(line.sku || '')}</td><td>${escHtml(line.product || line.name || '')}${line.line_status === 'cancelled' ? ' (cancelled)' : ''}</td><td class="num">${SOList.number(line.quantity_lb)} ${unit}</td><td class="num">${SOList.number(remaining)} ${unit}</td></tr>`;
    }
    return html + '</tbody></table></div>';
  }

  function bindOrderRowActions(container) {
    container.querySelectorAll('.so-open-detail').forEach(button => button.addEventListener('click', () => openOrderDetail(button.dataset.orderId)));
    container.querySelectorAll('.so-exit-action').forEach(button => button.addEventListener('click', () => {
      const order = state.ordersData.find(o => String(o.order_id) === button.dataset.orderId);
      SOList.closeExplanation();
      SOListActions.open(order, { action: button.dataset.action, request: fetchSalesAPI, format: SOList.number, onCommitted: refreshOrders, trigger: button });
    }));
    container.querySelectorAll('.so-source-document').forEach(button => button.addEventListener('click', async () => {
      button.disabled = true;
      try {
        const data = await fetchSalesAPI('/purchase-documents/' + button.dataset.docId + '/url');
        window.open(data.url, '_blank', 'noopener');
      } catch (error) { showError('orders-error', error.accessUnavailable?error.message:'Couldn’t open the customer PO. Please try again.'); }
      finally { button.disabled = false; }
    }));
  }

  async function postOrderReady(order, ready, note) {
    await FLDashboard.ready;
    if (FLDashboard.writesEnabled) {
      sessionStorage.setItem('fl-order-ready-draft', JSON.stringify({ order_id: order.order_id, ready, note: note || null }));
      location.assign(FLReceipts.page('office.html', { action: 'mark_order_ready', order: order.order_id }));
      return null; // Navigation opens an editable draft; no change is recorded yet.
    }
    return fetchSalesAPI('/sales-orders/' + encodeURIComponent(order.order_number) + '/ready', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ready, by: 'floor', note: note || null })
    });
  }

  function updateCachedOrderReady(orderId, flag) {
    state.orderReadyFlags.set(String(orderId), { ...flag });
    const order = state.ordersData.find(o => String(o.order_id) === String(orderId));
    if (!order) return;
    order.ready = Boolean(flag.ready);
    order.ready_at = flag.ready_at || null;
    order.ready_by = flag.ready_by || 'floor';
    order.note = flag.note || null;
  }

  function bindOrderReadyNoteControls(container) {
    container.querySelectorAll('.order-ready-note-save').forEach(btn => {
      btn.addEventListener('click', async (ev) => {
        ev.stopPropagation();
        const orderId = btn.dataset.orderId;
        const order = state.ordersData.find(o => String(o.order_id) === String(orderId));
        const input = container.querySelector(`.order-ready-note-input[data-order-id="${orderId}"]`);
        if (!order || !input || order.state !== 'open' || state.orderReadyWrites.has(String(orderId))) return;
        state.orderReadyWrites.add(String(orderId)); state.orderReadyWriteCount = (state.orderReadyWriteCount || 0) + 1;
        order.readyInFlight = true;
        const oldNote = order.note || null;
        order.note = input.value.trim() || null;
        btn.disabled = true;
        try {
          const saved = await postOrderReady(order, Boolean(order.ready), order.note);
          if (!saved) { order.note = oldNote; return; }
          updateCachedOrderReady(orderId, saved);
          state.orderReadyWrites.delete(String(orderId));
          order.readyInFlight = false;
          renderOrdersList();
        } catch (e) {
          order.note = oldNote;
          showError('orders-error', 'Couldn’t save the ready-to-ship note. Please try again.');
        } finally {
          order.readyInFlight = false;
          state.orderReadyWrites.delete(String(orderId));
          btn.disabled = false;
        }
      });
    });
  }

  function bindOrderReadyToggles(container) {
    container.querySelectorAll('.order-ready-checkbox').forEach(checkbox => {
      checkbox.addEventListener('change', async () => {
        const order = state.ordersData.find(o => String(o.order_id) === checkbox.dataset.orderId);
        if (!order || state.orderReadyWrites.has(String(order.order_id))) { if (order) checkbox.checked = Boolean(order.ready); return; }
        state.orderReadyWrites.add(String(order.order_id)); state.orderReadyWriteCount = (state.orderReadyWriteCount || 0) + 1;
        const restoreFocus = checkbox === document.activeElement;
        const previous = Boolean(order.ready);
        order.readyInFlight = true;
        checkbox.disabled = true;
        try {
          const saved = await postOrderReady(order, checkbox.checked, order.note || null);
          if (!saved) { checkbox.checked = previous; return; }
          updateCachedOrderReady(order.order_id, saved);
          await refreshOrders();
        } catch (_) {
          checkbox.checked = previous;
          showError('orders-error', 'Couldn’t update Ready to ship. Please try again.');
        } finally {
          order.readyInFlight = false;
          state.orderReadyWrites.delete(String(order.order_id));
          const updated = state.ordersData.find(o => String(o.order_id) === String(order.order_id));
          if (updated) updated.readyInFlight = false;
          const replacement = document.querySelector(`.order-ready-checkbox[data-order-id="${order.order_id}"]`);
          if (replacement) replacement.disabled = false;
          if (restoreFocus) (replacement || document.querySelector('[data-orders-tab][aria-selected="true"]'))?.focus({ preventScroll: true });
        }
      });
    });
  }

  function bindOrderExpandToggles(container) {
    container.querySelectorAll('.order-expand-toggle').forEach(btn => {
      btn.addEventListener('click', async (ev) => {
        // Keep this control independent of the row click (which opens the detail page)
        ev.stopPropagation();
        const orderId = btn.dataset.orderId;
        const detailRow = container.querySelector(`.order-lines-row[data-order-id="${orderId}"]`);
        if (!detailRow) return;
        const contentCell = detailRow.querySelector('.order-lines-content');

        const expanding = detailRow.classList.contains('hidden');
        if(expanding)FLDesign.setRecord({type:'order',id:orderId});
        detailRow.classList.toggle('hidden', !expanding);
        btn.classList.toggle('expanded', expanding);
        btn.setAttribute('aria-expanded', expanding ? 'true' : 'false');
        btn.setAttribute('title', expanding ? 'Hide line items' : 'Show line items');

        // Collapsing, or already rendered — nothing more to do (allows multiple open at once)
        if (!expanding || detailRow.dataset.loaded === 'true') return;

        contentCell.innerHTML = '<div class="loading-indicator">Loading line items…</div>';
        try {
          let data = state.orderLinesCache[orderId];
          if (!data) {
            data = await fetchSalesAPI('/sales/orders/' + orderId);
            state.orderLinesCache[orderId] = data;
          }
          await currentOrderGrants();
          contentCell.innerHTML = renderOrderLinesContent(data);
          bindOrderReadyNoteControls(contentCell);
          bindOrderRowActions(contentCell);
          detailRow.dataset.loaded = 'true';
        } catch (e) {
          const summary = state.ordersData.find(o => String(o.order_id) === orderId);
          contentCell.innerHTML = renderOrderLinesContent({ ...summary, lines: [] }) + '<p class="order-lines-error">'+escHtml(e.accessUnavailable?e.message:'Couldn’t load line items. Collapse and reopen to try again.')+'</p>';
          bindOrderRowActions(contentCell);
          bindOrderReadyNoteControls(contentCell);
        }
      });
    });
  }

  async function openOrderDetail(orderId, options = {}) {
    FLDesign.setRecord({type:'order',id:orderId});
    const listView = document.getElementById('orders-list-view');
    const detailView = document.getElementById('order-detail-view');
    const container = document.getElementById('order-detail-container');

    listView.style.display = 'none';
    detailView.classList.remove('hidden');
    hideError('order-detail-error');
    container.innerHTML = '<div class="loading-indicator">Loading order detail...</div>';

    try {
      const [data, allocations] = await Promise.all([
        fetchSalesAPI('/sales/orders/' + orderId, options),
        fetchSalesAPI('/sales/orders/' + orderId + '/allocations', options),
        loadOrderGrants(options)
      ]);
      await ensureOrderDetailFlag(data, options).catch(() => {});
      await currentOrderGrants(options);
      state.currentOrderDetail = data;
      state.currentOrderAllocations = allocations;
      state.orderDetailEditMode = false;
      state.orderLinesCache[orderId] = data;
      renderOrderDetail(data, container);
    } catch (e) {
      container.innerHTML = '';
      showError('order-detail-error', 'Failed to load order detail: ' + e.message);
    }
  }

  async function refreshOrderDetail(orderId, successMessage) {
    const container = document.getElementById('order-detail-container');
    const [data, allocations] = await Promise.all([
      fetchSalesAPI('/sales/orders/' + orderId),
      fetchSalesAPI('/sales/orders/' + orderId + '/allocations'),
      loadOrderGrants()
    ]);
    await ensureOrderDetailFlag(data).catch(() => {});
    await currentOrderGrants();
    state.currentOrderDetail = data;
    state.currentOrderAllocations = allocations;
    state.orderDetailEditMode = false;
    state.orderLinesCache[orderId] = data;
    const existing = state.ordersData.find(order => String(order.order_id) === String(orderId));
    if (existing) Object.assign(existing, data, { ready: Boolean(data.ready ?? data.floor_ready ?? existing.ready) });
    renderOrderDetail(data, container, false, successMessage || '');
  }

  function flattenFinishedGoodsInventory(data) {
    const inventory = {};
    for (const panel of (data.panels || [])) {
      for (const product of (panel.products || [])) {
        inventory[(product.product_name || '').toLowerCase()] = {
          productName: product.product_name,
          onHandLbs: Number(product.on_hand_lbs || 0),
          caseWeightLb: product.case_weight_lb || panel.case_weight_lb || null
        };
      }
    }
    return inventory;
  }

  async function getSalesOrderInventory() {
    if (state.salesOrderInventory.data) return state.salesOrderInventory.data;
    if (!state.salesOrderInventory.promise) {
      state.salesOrderInventory.error = null;
      state.salesOrderInventory.promise = fetchAPI('/inventory/finished-goods')
        .then(data => {
          state.salesOrderInventory.data = flattenFinishedGoodsInventory(data);
          return state.salesOrderInventory.data;
        })
        .catch(err => {
          state.salesOrderInventory.error = err;
          state.salesOrderInventory.promise = null;
          throw err;
        });
    }
    return state.salesOrderInventory.promise;
  }

  function orderLineQuantities(line) {
    const readiness = line.readiness || {};
    const service = Boolean(line.is_non_weight || line.is_service || readiness.ordered_lb === null);
    const ordered = Number((service ? line.unit_quantity : null) ?? line.quantity_lb ?? readiness.ordered_lb ?? 0);
    const effectiveShipped = readiness.shipped_effective_lb ?? line.shipped_effective_lb;
    const shipped = effectiveShipped == null && service ? null : Number(effectiveShipped ?? 0);
    const serviceRemaining = line.remaining_units ?? line.remaining_lb;
    const remaining = service ? (serviceRemaining == null ? null : Number(serviceRemaining)) : Number(readiness.remaining_lb ?? line.remaining_effective_lb ?? Math.max(0, ordered - shipped));
    return { service, ordered, shipped, remaining, allocated: Number(readiness.allocated_lb ?? line.allocated_lb ?? 0), unallocated: Number(readiness.unallocated_need_lb ?? line.unallocated_lb ?? 0) };
  }

  function renderOrderInventoryContent(line, inventoryByProduct) {
    if (!line) return '<p class="order-inventory-message">Inventory could not be matched to this line. Refresh the order and try again.</p>';
    const inventory = inventoryByProduct[(line.product || line.name || '').toLowerCase()];
    const caseWeight = inventory?.caseWeightLb || getSalesOrderLineCaseSizeLb(line);
    const onHand = inventory?.onHandLbs ?? 0;
    const remaining = orderLineQuantities(line).remaining;
    const quantities = [['On hand', onHand], ['Remaining', remaining], ['Stock after remaining demand', onHand - remaining]];
    return '<table class="order-inventory-table"><thead><tr><th>Inventory</th><th class="num">Pounds</th><th class="num">Units</th><th class="num">Pallets</th></tr></thead><tbody>' + quantities.map(([label, pounds]) => {
      const units = caseWeight ? pounds / caseWeight : null;
      const palletEstimate = PalletCalculations.calculateLinePallets(line, units == null ? null : Math.abs(units)).calculatedPallets;
      const pallets = palletEstimate == null ? null : Math.sign(units) * palletEstimate;
      return `<tr><th>${label}</th><td class="num">${SOList.number(pounds)} lb</td><td class="num">${SOList.number(units)}</td><td class="num">${SOList.number(pallets, 'pallets')}</td></tr>`;
    }).join('') + '</tbody></table>';
  }

  function bindOrderInventoryToggles(container, lines) {
    const linesById = new Map(lines.map(line => [String(line.line_id), line]));
    container.querySelectorAll('.order-inventory-toggle').forEach(btn => {
      btn.addEventListener('click', async () => {
        const lineId = btn.dataset.lineId;
        const detailRow = document.getElementById(`order-inventory-${lineId}`);
        const detailCell = detailRow ? detailRow.querySelector('td') : null;
        if (!detailRow || !detailCell) return;

        const expanding = detailRow.classList.contains('hidden');
        if(expanding)FLDesign.setRecord({type:'order',id:state.currentOrderDetail?.order_id});
        detailRow.classList.toggle('hidden', !expanding);
        btn.setAttribute('aria-expanded', expanding ? 'true' : 'false');
        if (!expanding || detailRow.dataset.loaded === 'true') return;

        detailCell.innerHTML = '<div class="loading-indicator order-inventory-message">Loading\u2026</div>';
        try {
          const inventoryByProduct = await getSalesOrderInventory();
          detailCell.innerHTML = renderOrderInventoryContent(linesById.get(String(lineId)), inventoryByProduct);
          detailRow.dataset.loaded = 'true';
        } catch (e) {
          detailCell.innerHTML = '<div class="loading-indicator order-inventory-message">Unable to load inventory</div>';
        }
      });
    });
  }

  // What the signed-in person may change, from FL (GET /auth/whoami). Unknown means view only:
  // FL refuses the change anyway, and the page never offers what it cannot confirm.
  // An answer that started before another name was chosen is about the previous person: ask again.
  async function loadOrderGrants(options = {}) {
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const epoch = state.orderPersonEpoch || 0;
      let grants = null, person = null;
      try {
        const who = await fetchSalesAPI('/auth/whoami', options);
        grants = who && typeof who.permissions === 'object' && who.permissions ? who.permissions : null;
        person = who?.actor?.name || null;
      } catch (_) { /* unknown: view only */ }
      if ((state.orderPersonEpoch || 0) !== epoch) continue;
      state.orderGrants = grants; state.orderGrantsPerson = person; state.orderGrantsEpoch = epoch;
      return grants;
    }
    state.orderGrants = null; state.orderGrantsPerson = null; state.orderGrantsEpoch = state.orderPersonEpoch || 0;
    return null;
  }

  // Grants that belong to the name chosen now (a name chosen while the order was loading counts).
  async function currentOrderGrants(options = {}) {
    if (state.orderGrantsEpoch !== (state.orderPersonEpoch || 0)) await loadOrderGrants(options);
    return state.orderGrants;
  }

  // Another name chosen on this tab: what the order page offers follows the new person.
  // Edits in progress are dropped, because they would be recorded under the new name.
  window.addEventListener('fl-person-change', async () => {
    state.orderPersonEpoch = (state.orderPersonEpoch || 0) + 1;
    const container = document.getElementById('order-detail-container');
    const detail = document.getElementById('order-detail-view');
    await refreshExpandedOrders();
    if (!state.currentOrderDetail || !container || !detail || detail.classList.contains('hidden')) return;
    if (state.orderEditSaving) return;
    await currentOrderGrants();
    state.orderDetailEditMode = false;
    renderOrderDetail(state.currentOrderDetail, container, false);
  });

  // Orders expanded in the list offer Close, Cancel and Reopen: draw them again for the new person.
  async function refreshExpandedOrders() {
    const rows = [...document.querySelectorAll('#orders-table-container .order-lines-row[data-loaded="true"]')];
    if (!rows.length) return;
    rows.forEach(row => row.querySelectorAll('.so-exit-action').forEach(button => button.remove()));
    await currentOrderGrants();
    for (const row of rows) {
      const data = state.orderLinesCache[row.dataset.orderId];
      const cell = row.querySelector('.order-lines-content');
      if (!data || !cell || !row.isConnected) continue;
      const note = cell.querySelector('.order-ready-note-input')?.value;
      cell.innerHTML = renderOrderLinesContent(data);
      if (note != null && cell.querySelector('.order-ready-note-input')) cell.querySelector('.order-ready-note-input').value = note;
      bindOrderReadyNoteControls(cell);
      bindOrderRowActions(cell);
    }
  }

  function orderGrant(action) {
    return Boolean(state.orderGrants && state.orderGrants[action] === true);
  }

  // Close, cancel and reopen a whole order (Michael, 2026-12-16): only for a person FL lets do it.
  function orderExitGrant(action) {
    return orderGrant(action + '_order');
  }

  function canEditOrderHeader(order) {
    return order.state === 'open' && order.fulfillment === 'unshipped';
  }

  function parseApiErrorMessage(error) {
    if(error?.accessUnavailable)return error.message;
    const detail = apiErrorDetail(error) || {};
    const messages = {
      ORDER_HEADER_LOCKED: 'The ledger has locked this order’s header. Close this edit and ask the office to update the ship-by date or notes.',
      QTY_BELOW_SHIPPED_EFFECTIVE: 'The quantity cannot be lower than the pounds already shipped. Check the line’s shipment total and try again.',
      INVALID_LINE_QUANTITY: 'Enter a line quantity greater than zero.',
      LINE_NOT_FOUND: 'This line changed or can no longer be edited. Refresh the order before trying again.',
      ORDER_NOT_OPEN: 'This order is no longer open. Refresh the order to see its current state.'
    };
    if (messages[detail.error_code]) return messages[detail.error_code];
    // FL's own words for the newer refusals (person not allowed, reason missing, shipped part).
    if (typeof detail.message === 'string' && detail.message.trim()) return detail.message + (detail.message_es ? ' / ' + detail.message_es : '');
    return (error?.status === 403 ? (globalThis.FLLayout?.t('You cannot change this order. Luz, Miriam or Michael can.','No puedes cambiar este pedido. Luz, Miriam o Michael pueden hacerlo.')??'You cannot change this order. Luz, Miriam or Michael can. / No puedes cambiar este pedido. Luz, Miriam o Michael pueden hacerlo.') : (globalThis.FLLayout?.t('The save was not confirmed. Refresh the order and check what was saved before trying again.','No se confirmó el cambio. Actualiza el pedido y revisa qué se guardó antes de intentarlo otra vez.')??'The save was not confirmed. Refresh the order and check what was saved before trying again. / No se confirmó el cambio. Actualiza el pedido y revisa qué se guardó antes de intentarlo otra vez.'));
  }

  function setOrderDetailMessage(container, message, kind) {
    const el = container.querySelector('.order-edit-message');
    if (!el) return;
    el.textContent = message || '';
    el.className = 'order-edit-message';
    if (message) el.classList.add(kind === 'success' ? 'success' : 'error');
  }

  function canEditOrderLines(order) {
    return order.state === 'open' && (order.lines || []).some(line => !['fulfilled', 'cancelled'].includes(line.line_status));
  }

  // What the saved price is per. FL prices a line per the unit it was entered in
  // (pounds per pound, cases per case); it sends that as price_basis. Lines saved
  // before units were recorded are per case when the product has a case weight.
  function orderLinePriceBasis(line) {
    if (line.is_service || line.is_non_weight || line.unit === 'each') return 'per unit';
    if (line.unit === 'bags') return 'per bag';
    if (line.unit === 'boxes') return 'per box';
    if (line.unit === 'lb') return 'per lb';
    if (line.unit === 'cases') return 'per case';
    if (line.price_basis === 'per_lb') return 'per lb';
    return Number(line.case_size_lb) > 0 ? 'per case' : 'per lb';
  }

  function orderLineCaseSize(line) {
    const size = Number(line.case_size_lb);
    return !line.is_service && !line.is_non_weight && Number.isFinite(size) && size > 0 ? size : null;
  }

  function orderCasesText(pounds, caseSize) {
    if (!caseSize || !Number.isFinite(Number(pounds))) return '';
    const cases = Math.round(Number(pounds) / caseSize * 100) / 100;
    return `${SOList.number(cases, Number.isInteger(cases) ? 'number' : 'pallets')} ${cases === 1 ? 'case' : 'cases'}`;
  }

  const roundCents = value => Math.round((value + Number.EPSILON) * 100) / 100;

  // A line's amount by FL's live rule (PR 263, main.py _order_line_contract): a line entered in
  // pounds is priced per pound, one entered in cases, bags or boxes per that unit, a service per
  // unit. Lines saved before units were recorded are per case when the product has a case weight.
  // FL saves the real amount; this only shows it while editing.
  // Exact decimal arithmetic, so the page shows the cents FL saves. A value is read the way
  // the server reads it: a number as Python's str(float) (the shortest form, exponents included),
  // a typed string as written. Anything else is null, never an exception.
  function decimalOf(value) {
    const text = typeof value === 'number' ? (Number.isFinite(value) ? String(value) : '') : String(value ?? '').trim();
    const m = /^\+?(\d*)(?:\.(\d*))?(?:e([+-]?\d+))?$/i.exec(text);
    if (!m || (!m[1] && !m[2])) return null;
    const frac = m[2] || '', exponent = Number(m[3] || 0);
    if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 400) return null;
    let digits = BigInt((m[1] || '0') + frac), scale = frac.length - exponent;
    if (scale < 0) { digits *= 10n ** BigInt(-scale); scale = 0; }
    return { digits, scale };
  }
  // Python's Decimal division in the default context: 28 significant digits, halves to even.
  function decimalDivide(a, b) {
    if (!a || !b || b.digits === 0n) return null;
    if (a.digits === 0n) return { digits: 0n, scale: 0 };
    const num = a.digits * 10n ** BigInt(b.scale), den = b.digits * 10n ** BigInt(a.scale);
    const quotientAt = shift => shift >= 0 ? [num * 10n ** BigInt(shift), den] : [num, den * 10n ** BigInt(-shift)];
    let shift = 28 - num.toString().length + den.toString().length, n, d, q;
    for (;;) {
      [n, d] = quotientAt(shift); q = n / d;
      const length = q.toString().length;
      if (length > 28) shift -= 1; else if (length < 28 && q !== 0n && (n % d) !== 0n) shift += 1; else break;
    }
    const rest = (n % d) * 2n;
    if (rest > d || (rest === d && q % 2n === 1n)) q += 1n;
    return shift >= 0 ? { digits: q, scale: shift } : { digits: q * 10n ** BigInt(-shift), scale: 0 };
  }
  // Server rule for lines with a unit (main.py _order_line_contract): quantity × price, half-up to cents.
  function halfUpCents(quantity, price) {
    const a = typeof quantity === 'object' && quantity && 'digits' in quantity ? quantity : decimalOf(quantity), b = decimalOf(price);
    if (!a || !b) return null;
    // Python multiplies in the default context too: the product keeps 28 significant digits
    // (halves to even) before the cents are rounded half-up.
    let product = a.digits * b.digits, scale = a.scale + b.scale;
    const extra = product.toString().length - 28;
    if (extra > 0) {
      const divisor = 10n ** BigInt(extra), rest = (product % divisor) * 2n;
      product /= divisor;
      if (rest > divisor || (rest === divisor && product % 2n === 1n)) product += 1n;
      scale -= extra;
    }
    let cents;
    if (scale <= 2) cents = product * 10n ** BigInt(2 - scale);
    else {
      const divisor = 10n ** BigInt(scale - 2);
      cents = product / divisor;
      if ((product % divisor) * 2n >= divisor) cents += 1n;
    }
    return Number(cents / 100n) + Number(cents % 100n) / 100;
  }
  // Python's round() on a float: the exact binary value rounded, halves to the even neighbour.
  // An exact half at two places only happens for odd multiples of 1/8 (0.125, 0.375, ...).
  function pyRound(value, places = 0) {
    if (!Number.isFinite(value)) return NaN;
    if (places === 0) {
      const floor = Math.floor(value), diff = value - floor;
      if (diff === 0.5) return floor % 2 === 0 ? floor : floor + 1;
      return Math.round(value);
    }
    const eighths = value * 8;
    if (places === 2 && Number.isInteger(eighths) && eighths % 2 !== 0) {
      const floor = Math.floor(value * 100);
      return (floor % 2 === 0 ? floor : floor + 1) / 100;
    }
    return Number(value.toFixed(places));   // toFixed rounds the exact binary value
  }

  // A line's amount by the rule live now (PR 263, main.py _order_line_contract): pounds at the
  // per-pound price, cases at the per-case price, services per unit. Lines from before that rule
  // (no unit saved) are valued as get_sales_order values them: whole cases (Python rounding) × price.
  function orderLineAmount(line, pounds, price) {
    if (price == null || price === '' || !Number.isFinite(Number(price)) || Number(price) < 0) return null;
    const size = Number(line.case_size_lb);
    if (line.unit === 'each' || ((line.is_service || line.is_non_weight) && line.unit)) {
      const count = line.quantity ?? line.unit_quantity;
      return Number.isFinite(Number(count)) ? halfUpCents(count, price) : null;
    }
    if (!Number.isFinite(Number(pounds))) return null;
    // Pounds unchanged: FL keeps the quantity as ordered (1.0001 bags, not 0.5001 lb ÷ 0.5) and
    // prices that (_update_order_line_core). Codex 290-f.
    if (['lb', 'cases', 'bags', 'boxes'].includes(line.unit) && line.quantity != null && line.quantity_lb != null
        && Number(pounds) === Number(line.quantity_lb) && Number.isFinite(Number(line.quantity))) return halfUpCents(line.quantity_exact ?? line.quantity, price);
    if (line.unit === 'lb') return halfUpCents(Number(pounds), price);
    // Cases, bags, boxes: count = pounds ÷ case weight in decimal, as the server divides.
    if (['cases', 'bags', 'boxes'].includes(line.unit)) return size > 0 ? halfUpCents(decimalDivide(decimalOf(Number(pounds)), decimalOf(size)), price) : null;
    // get_sales_order for older lines: whole cases (Python rounding) × price, or pounds × price
    // when the product has no case weight or the line rounds to no case at all.
    const cases = size > 0 ? pyRound(Number(pounds) / size) : 0;
    return pyRound((cases ? cases : Number(pounds)) * Number(price), 2);
  }

  function orderMoney(value) {
    return value == null ? '' : SOList.number(value, 'money');
  }

  // Order total: every line that is not cancelled, at the amount FL saved.
  function orderTotal(lines) {
    let total = 0, priced = false;
    for (const line of lines || []) {
      if (line.line_status === 'cancelled') continue;
      const amount = line.amount ?? line.line_value;
      if (amount == null) continue;
      total += Number(amount); priced = true;
    }
    return priced ? roundCents(total) : null;
  }

  function orderLineShipped(line) {
    const shipped = Number(orderLineQuantities(line).shipped || 0);
    return shipped > 0.0001 ? shipped : 0;
  }

  // A cancelled line stays on the order, crossed out, with who cancelled it, when and why.
  function orderLineCancelledText(line) {
    const c = line.cancelled;
    if (!c) return 'Cancelled. No reason was recorded (cancelled before reasons were asked).';
    return ['Cancelled' + (c.by ? ' by ' + c.by : ''), c.at ? SOList.stamp(c.at) : '', c.reason ? 'Reason: ' + c.reason : ''].filter(Boolean).join(' · ');
  }

  // A line lowered to exactly what shipped: who dropped the rest, when and why.
  function orderLineDroppedText(line) {
    const d = line.dropped_rest;
    return [`Rest not shipped: ${SOList.number(d.dropped_lb)} lb dropped${d.by ? ' by ' + d.by : ''}`, d.at ? SOList.stamp(d.at) : '', 'Reason: ' + d.reason].filter(Boolean).join(' · ');
  }

  // True when these pounds are exactly what already shipped on a line that still had more to ship:
  // saving them drops the rest, so FL asks why. Pounds are compared as FL keeps them (4 decimals).
  function dropsOrderLineRest(row, line, pounds) {
    if (line.unit === 'each' || !Number.isFinite(pounds)) return false;
    const four = value => Math.round(Number(value) * 10000);
    const shipped = four(row.dataset.shippedLb || orderLineShipped(line));
    return shipped > 0 && four(pounds) === shipped && four(pounds) < four(line.quantity_lb || 0);
  }

  function orderLineDropRow(container, lineId) {
    return container.querySelector(`tr.order-line-drop-row[data-line-id="${CSS.escape(lineId)}"]`);
  }

  function syncOrderLineDrops(container, order) {
    for (const row of container.querySelectorAll('tr.order-line-edit-row')) {
      const line = (order.lines || []).find(item => String(item.line_id) === String(row.dataset.lineId));
      const input = row.querySelector('.order-line-qty-input');
      const reasonRow = orderLineDropRow(container, row.dataset.lineId);
      if (line && input && reasonRow) reasonRow.classList.toggle('hidden', input.value === '' || !dropsOrderLineRest(row, line, Number(input.value)));
    }
  }

  // Cases and pounds boxes on one line stay in step; pounds is what FL saves.
  function syncOrderLineQuantity(row, source) {
    const cases = row.querySelector('.order-line-cases-input');
    const pounds = row.querySelector('.order-line-qty-input');
    const size = Number(row.dataset.caseSizeLb);
    if (!cases || !pounds || !(size > 0)) return;
    if (source === cases) {
      pounds.value = cases.value === '' || !Number.isFinite(Number(cases.value)) ? '' : String(Math.round(Number(cases.value) * size * 10000) / 10000);
    } else {
      cases.value = pounds.value === '' || !Number.isFinite(Number(pounds.value)) ? '' : String(Math.round(Number(pounds.value) / size * 100) / 100);
    }
  }

  function canChangeOrder(order) {
    return orderGrant('update_order_line') && (canEditOrderHeader(order) || canEditOrderLines(order) || canAddOrderLines(order));
  }

  function canAddOrderLines(order) {
    return order.state === 'open' && !['shipped', 'invoiced', 'cancelled'].includes(order.status);
  }

  // Luz or Michael: the ordered quantity of a line that already shipped, with the paperwork photo and a
  // reason (Michael, 2026-12-09). The form is on the Office page; FL checks the person, photo and reason.
  function renderShippedCorrection(order, editMode) {
    if (editMode || !orderGrant('correct_shipped_quantity') || !['open', 'closed'].includes(order.state)) return '';
    const shipped = (order.lines || []).some(line => line.line_status !== 'cancelled' && !line.is_service && line.unit !== 'each' && orderLineShipped(line));
    if (!shipped) return '';
    return '<div class="order-detail-actions"><a data-fl-write-ui class="btn-secondary order-correct-shipped" href="'
      + escAttr(FLReceipts.page('office.html', { action: 'correct_shipped_quantity', order: order.order_id }))
      + '">Correct a quantity after shipping</a></div>';
  }

  function renderOrderEditActions(order, editMode) {
    if (!canEditOrderHeader(order) && !canEditOrderLines(order) && !canAddOrderLines(order)) return '';
    if (!orderGrant('update_order_line')) {
      const who = state.orderGrantsPerson;
      return `<p class="order-view-only">${state.orderGrants
        ? `View only${who ? ' for ' + escHtml(who) : ''}: Luz, Miriam or Michael can change this order.`
        : 'View only: Factory Ledger could not confirm who is signed in. Reload the page to edit.'}</p>`;
    }
    if (editMode) {
      return '<div class="order-detail-actions">' +
        '<button type="button" class="btn-secondary order-save-btn">Save changes</button>' +
        '<button type="button" class="btn-secondary order-cancel-edit-btn">Discard changes</button></div>';
    }
    return '<div class="order-detail-actions"><button type="button" class="btn-secondary order-edit-toggle-btn">Edit order</button></div>';
  }

  // Order edits are saved from this page through FL's ticket path: FL prepares
  // the change, then records it under the selected person. Nothing is recorded
  // when FL returns a blocker or a warning that needs a person's acknowledgement.
  // samePerson (optional) runs before every request and throws when another name was chosen,
  // so nothing more is recorded under a name the person did not start with.
  async function recordOrderTicket(path, body, samePerson = () => {}) {
    // samePerson (optional) throws when another name was chosen since Save. It runs before every
    // request (nothing is sent) and after a draft comes back (the name header is added while
    // sending, so the draft may belong to the new name). A confirmed commit is saved, whatever
    // name is chosen afterwards: FL commits a ticket only for the person who prepared it.
    const post = async (url, payload, checkAfter = false) => {
      samePerson('before');
      const answer = await fetchSalesAPI(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      if (checkAfter) samePerson('after');
      return answer;
    };
    const draft = await post(path, { client_source: 'dashboard', ...body }, true);
    if (!draft || !draft.ticket || !draft.payload_hash) throw new Error((globalThis.FLLayout?.t('No draft came back. Refresh the order, check the line and prepare the change again.','No llegó el borrador. Actualiza el pedido, revisa la línea y vuelve a preparar el cambio.')??'No draft came back. Refresh the order, check the line and prepare the change again. / No llegó el borrador. Actualiza el pedido, revisa la línea y vuelve a preparar el cambio.'));
    const stop = (draft.blockers || [])[0] || (draft.warnings || []).find(w => w.requires_ack !== false);
    if (stop || draft.can_commit !== true) {
      const error = new Error((stop && stop.message) || (globalThis.FLLayout?.t('The change could not be prepared. Refresh the order and review the edited fields.','No se pudo preparar el cambio. Actualiza el pedido y revisa los campos que cambiaste.')??'The change could not be prepared. Refresh the order and review the edited fields. / No se pudo preparar el cambio. Actualiza el pedido y revisa los campos que cambiaste.'));
      error.orderEditMessage = error.message;
      throw error;
    }
    // No answer (or a server error) to a commit means the change may or may not be
    // recorded. FL returns the saved receipt when the same ticket is committed again,
    // so one retry is safe; after that the outcome is reported as unknown, never as "not saved".
    // A name change after a commit went out also leaves its outcome unknown: FL refuses a
    // retry under another name (TICKET_WRONG_USER) whether or not the first one was saved.
    const commit = () => post('/tickets/' + encodeURIComponent(draft.ticket) + '/commit',
      { payload_hash: draft.payload_hash, acknowledged_warnings: [] });
    const unanswered = error => !error || (!error.status && !error.personChanged) || error.status >= 500;
    let result;
    try { result = await commit(); }
    catch (first) {
      if (first && first.personChanged && first.beforeSending) throw first;   // nothing was sent
      if (first && first.personChanged) { first.outcomeUnknown = true; throw first; }   // sent; answer not used
      if (!unanswered(first)) throw first;
      // The first commit may already be saved. Any failure of the retry (no answer, a name
      // change, a sign-in that expired, FL refusing another person's ticket) cannot show it
      // was not, so the outcome stays unknown and the page reloads the order as FL has it.
      try { result = await commit(); }
      catch (second) {
        if (second && typeof second === 'object') second.outcomeUnknown = true;
        throw second;
      }
    }
    if (!result || typeof result.receipt_number !== 'string' || !result.receipt_number || result.success === false || result.held) {
      throw new Error((globalThis.FLLayout?.t('No receipt came back. Refresh the order and check the saved values before trying again.','No llegó el recibo. Actualiza el pedido y revisa los datos guardados antes de volver a intentarlo.')??'No receipt came back. Refresh the order and check the saved values before trying again. / No llegó el recibo. Actualiza el pedido y revisa los datos guardados antes de volver a intentarlo.'));
    }
    return result;
  }

  function orderEditErrorMessage(error) {
    if (error?.orderEditMessage) return error.orderEditMessage;
    if (error?.personSelect) return error.message;
    const detail = apiErrorDetail(error) || {};
    const known = ['ORDER_HEADER_LOCKED', 'QTY_BELOW_SHIPPED_EFFECTIVE', 'INVALID_LINE_QUANTITY', 'LINE_NOT_FOUND', 'ORDER_NOT_OPEN'];
    if (!known.includes(detail.error_code) && typeof detail.message === 'string' && detail.message) return detail.message;
    return parseApiErrorMessage(error);
  }

  function collectOrderHeaderChanges(container, order) {
    const dateInput = container.querySelector('.order-edit-ship-date');
    const notesInput = container.querySelector('.order-edit-notes');
    const body = {};
    if (dateInput && (dateInput.value || '') !== (order.requested_ship_date || '')) {
      // The order ticket could clear the ship-by date (null), but this page keeps it: removing it here waits for Michael's decision.
      if (!dateInput.value) return { error: 'The ship-by date cannot be removed here. Choose a date.' };
      body.requested_ship_date = dateInput.value;
    }
    // Cleared notes go as an empty text: the order ticket removes the notes for '' (and for null).
    if (notesInput && (notesInput.value || '') !== (order.notes || '')) body.notes = notesInput.value || '';
    if (body.notes === '' && order.notes_es) body.notes_es = '';   // never leave a Spanish note without its English one
    return { body: Object.keys(body).length ? body : null };
  }

  // Returns { changes } or { error }. Only edited lines are sent to FL.
  // FL keeps pounds and prices to 4 decimal places (numeric(14,4), numeric(10,4)) and works the
  // amount out from what it kept, so a finer value would save a different amount than shown.
  function beyondFourPlaces(text) {
    const m = /^[+-]?(\d*)(?:\.(\d*))?(?:e([+-]?\d+))?$/i.exec(String(text ?? '').trim());
    if (!m) return false;
    let digits = (m[1] || '') + (m[2] || ''), scale = (m[2] || '').length - Number(m[3] || 0);
    if (!/[1-9]/.test(digits)) return false;   // zero, however it is written (0e-6)
    while (scale > 0 && digits.endsWith('0')) { digits = digits.slice(0, -1); scale -= 1; }
    return scale > 4;
  }

  function collectOrderLineChanges(container, order) {
    const changes = [];
    for (const row of container.querySelectorAll('tr.order-line-edit-row')) {
      const lineId = row.dataset.lineId;
      const original = (order.lines || []).find(line => String(line.line_id) === String(lineId));
      if (!original || row.dataset.cancelling === '1') continue;
      const qtyInput = row.querySelector('.order-line-qty-input');
      const priceInput = row.querySelector('.order-line-price-input');
      if (!priceInput || (!qtyInput && original.unit !== 'each')) continue;
      const body = {};
      const nextQty = !qtyInput || qtyInput.value === '' ? null : Number(qtyInput.value);
      const nextPrice = priceInput.value === '' ? null : Number(priceInput.value);
      if (nextQty != null && !(Number.isFinite(nextQty) && nextQty > 0)) return { error: 'Enter a quantity greater than zero.' };
      if (nextPrice != null && !(Number.isFinite(nextPrice) && nextPrice >= 0)) return { error: (globalThis.FLLayout?.t('The price is invalid. Enter zero or a positive number.','El precio no es válido. Escribe cero o un número positivo.')??'The price is invalid. Enter zero or a positive number. / El precio no es válido. Escribe cero o un número positivo.') };
      if (nextQty != null && beyondFourPlaces(qtyInput.value)) return { error: 'Pounds can have at most 4 decimal places.' };
      if (nextPrice != null && beyondFourPlaces(priceInput.value)) return { error: 'Price can have at most 4 decimal places.' };
      if (nextQty != null && nextQty !== Number(original.quantity_lb || 0)) body.quantity_lb = nextQty;
      const originalPrice = original.case_price == null ? null : Number(original.case_price);
      if (nextPrice !== originalPrice && !priceInput.disabled) {
        if (nextPrice == null) return { error: (globalThis.FLLayout?.t('The price cannot be blank. Enter the agreed price or restore the previous price.','Falta el precio. Escribe el precio acordado o recupera el anterior.')??'The price cannot be blank. Enter the agreed price or restore the previous price. / Falta el precio. Escribe el precio acordado o recupera el anterior.') };
        body.unit_price = nextPrice;
      }
      if (body.quantity_lb != null && dropsOrderLineRest(row, original, body.quantity_lb)) {
        const reason = (orderLineDropRow(container, lineId)?.querySelector('.order-line-drop-reason')?.value || '').trim();
        if (!reason) return { error: `Type why the rest of ${original.product || 'this line'} will not ship, or put the quantity back.` };
        body.reason = reason;
      }
      if (Object.keys(body).length) changes.push({ lineId, body });
    }
    return { changes };
  }

  // Lines marked "Cancel line": each needs the reason typed (FL refuses a cancel without one).
  function collectOrderLineCancels(container, order) {
    const cancels = [];
    for (const row of container.querySelectorAll('tr.order-line-edit-row[data-cancelling="1"]')) {
      const line = (order.lines || []).find(item => String(item.line_id) === String(row.dataset.lineId));
      const reasonRow = container.querySelector(`tr.order-line-cancel-row[data-line-id="${CSS.escape(row.dataset.lineId)}"]`);
      const reason = (reasonRow?.querySelector('.order-line-cancel-reason')?.value || '').trim();
      const name = line?.product || 'this line';
      if (!reason) return { error: `Type why ${name} is cancelled, or press Keep line.` };
      cancels.push({ lineId: row.dataset.lineId, body: { reason } });
    }
    return { cancels };
  }

  // Products added on the page: one add_order_lines ticket for all of them.
  function collectOrderNewLines(container) {
    const lines = [];
    for (const el of container.querySelectorAll('.order-new-line')) {
      const product = el._flProduct;
      const quantity = Number(el.querySelector('.order-new-qty')?.value);
      const unit = el.querySelector('.order-new-unit')?.value;
      const priceText = el.querySelector('.order-new-price')?.value ?? '';
      if (!product) return { error: 'Choose the product for each added line (search, then tap it), or remove the line.' };
      if (!(Number.isFinite(quantity) && quantity > 0)) return { error: `Enter a quantity greater than zero for ${product.label || product.name}.` };
      if (!['cases', 'lb', 'each'].includes(unit)) return { error: `Choose the unit for ${product.label || product.name}.` };
      if (unit === 'lb' && beyondFourPlaces(el.querySelector('.order-new-qty')?.value)) return { error: `Pounds can have at most 4 decimal places for ${product.label || product.name}.` };
      const line = { product_id: product.id, quantity, unit };
      if (priceText !== '') {
        const price = Number(priceText);
        if (!(Number.isFinite(price) && price >= 0)) return { error: `Price must be a valid number for ${product.label || product.name}.` };
        if (beyondFourPlaces(priceText)) return { error: `Price can have at most 4 decimal places for ${product.label || product.name}.` };
        line.unit_price = price;
      }
      lines.push(line);
    }
    return { lines };
  }

  async function saveOrderEdits(container) {
    await FLDashboard.ready;
    const order = state.currentOrderDetail;
    if (!order || state.orderEditSaving) return;
    const headerChanges = canEditOrderHeader(order) ? collectOrderHeaderChanges(container, order) : { body: null };
    if (headerChanges.error) return setOrderDetailMessage(container, headerChanges.error, 'error');
    const header = headerChanges.body;
    const collected = collectOrderLineChanges(container, order);
    if (collected.error) return setOrderDetailMessage(container, collected.error, 'error');
    const lines = collected.changes;
    const cancelled = collectOrderLineCancels(container, order);
    if (cancelled.error) return setOrderDetailMessage(container, cancelled.error, 'error');
    const added = collectOrderNewLines(container);
    if (added.error) return setOrderDetailMessage(container, added.error, 'error');
    const cancels = cancelled.cancels, newLines = added.lines;
    const total = lines.length + cancels.length + (newLines.length ? 1 : 0) + (header ? 1 : 0);
    if (!total) return setOrderDetailMessage(container, (globalThis.FLLayout?.t('Nothing was changed. Edit a field before saving or leave the form.','El pedido sigue igual. Cambia un campo para guardar o sal del formulario.')??'Nothing was changed. Edit a field before saving or leave the form. / El pedido sigue igual. Cambia un campo para guardar o sal del formulario.'), 'error');

    const button = container.querySelector('.order-save-btn');
    state.orderEditSaving = true;
    if (button) { button.disabled = true; button.textContent = 'Saving…'; }
    setOrderDetailMessage(container, '', 'success');
    hideError('order-detail-error');
    const base = '/sales/orders/' + encodeURIComponent(order.order_id);
    const receipts = [];
    let saved = 0;
    // Every change is recorded under the name that pressed Save. If another name is chosen
    // meanwhile, stop before the next request (Codex review of PR 290).
    const epoch = state.orderPersonEpoch || 0;
    const samePerson = (stage = 'before') => {
      if ((state.orderPersonEpoch || 0) === epoch) return;
      const error = new Error('Another name was chosen at the top while saving, so the rest was not saved. Choose your name again and save what is left.');
      error.orderEditMessage = error.message;
      error.personChanged = true;
      error.beforeSending = stage === 'before';
      throw error;
    };
    try {
      for (const change of lines) {
        receipts.push((await recordOrderTicket(base + '/lines/' + encodeURIComponent(change.lineId) + '/update/prepare', change.body, samePerson)).receipt_number);
        saved += 1;
      }
      for (const cancel of cancels) {
        receipts.push((await recordOrderTicket(base + '/lines/' + encodeURIComponent(cancel.lineId) + '/cancel/prepare', cancel.body, samePerson)).receipt_number);
        saved += 1;
      }
      if (newLines.length) { receipts.push((await recordOrderTicket(base + '/lines/prepare', { lines: newLines }, samePerson)).receipt_number); saved += 1; }
      if (header) { receipts.push((await recordOrderTicket(base + '/header/prepare', header, samePerson)).receipt_number); saved += 1; }
      globalThis.FLLayout?.work?.saved(container);
      const done = total === 1 ? `Saved. Receipt ${receipts[0]}.` : `Saved ${total} changes. Receipts ${receipts.join(', ')}.`;
      try { await refreshOrderDetail(order.order_id, done); }
      catch (_) { setOrderDetailMessage(container, done + ' The page could not refresh; reload it to see the saved order.', 'success'); }
    } catch (e) {
      const reason = orderEditErrorMessage(e);
      if (e && e.outcomeUnknown) {
        // FL did not answer the save. Show the order as FL has it rather than guess.
        const prefix = saved > 0 ? `Saved ${saved} of ${total} changes. ` : '';
        try {
          await refreshOrderDetail(order.order_id);
          const why = e.personChanged || (state.orderPersonEpoch || 0) !== epoch
            ? 'Another name was chosen at the top while the last change was being saved, so it may or may not be saved. '
            : 'Factory Ledger did not answer, so the last change may or may not be saved. ';
          setOrderDetailMessage(document.getElementById('order-detail-container'), prefix + why + 'This page now shows the order as Factory Ledger has it. Check it before saving again.', 'error');
        } catch (_) {
          setOrderDetailMessage(container, prefix + 'Factory Ledger did not answer, so the last change may or may not be saved. Reload the page and check the order before saving again.', 'error');
        }
      } else if (saved > 0) {
        // Some changes are already recorded: show the order as FL now has it.
        const message = `Saved ${saved} of ${total} changes. The next one was not saved: ${reason}`;
        try { await refreshOrderDetail(order.order_id); } catch (_) {}
        setOrderDetailMessage(document.getElementById('order-detail-container'), message, 'error');
      } else {
        // More shipped since this page loaded: FL asks for the reason, so show the box for it.
        const asked = apiErrorDetail(e);
        if (asked?.error_code === 'DROP_REASON_REQUIRED') {
          const row = container.querySelector(`tr.order-line-edit-row[data-line-id="${CSS.escape(lines[0].lineId)}"]`);
          if (row) { row.dataset.shippedLb = asked.shipped_lb; syncOrderLineDrops(container, order); }
        }
        setOrderDetailMessage(container, 'Not saved. ' + reason, 'error');
      }
    } finally {
      state.orderEditSaving = false;
      if (button && button.isConnected) { button.disabled = false; button.textContent = 'Save changes'; }
      // A name chosen while saving: show what the new person may do (the message stays).
      if ((state.orderPersonEpoch || 0) !== epoch) {
        const box = document.getElementById('order-detail-container');
        const shown = box?.querySelector('.order-edit-message');
        const message = shown?.textContent || '', kind = shown?.classList.contains('success') ? 'success' : 'error';
        try { await currentOrderGrants(); } catch (_) {}
        state.orderDetailEditMode = false;
        if (box && state.currentOrderDetail) { renderOrderDetail(state.currentOrderDetail, box, false); setOrderDetailMessage(box, message, kind); }
      }
    }
  }

  // Live amounts and order total while editing, by FL's pricing rule. Cancelled lines, and lines
  // marked to cancel, count nothing; FL recalculates and saves the real amounts on Save.
  function recalcOrderEditTotals(container, order) {
    let total = 0, priced = false;
    const add = amount => { if (amount != null && Number.isFinite(Number(amount))) { total += Number(amount); priced = true; } };
    for (const line of order.lines || []) {
      if (line.line_status === 'cancelled') continue;
      const row = container.querySelector(`tr.order-line-edit-row[data-line-id="${CSS.escape(String(line.line_id))}"]`);
      if (!row) { add(line.amount ?? line.line_value); continue; }
      const cell = row.querySelector('.order-line-amount');
      if (row.dataset.cancelling === '1') { if (cell) cell.textContent = 'Cancelled'; continue; }
      const qty = row.querySelector('.order-line-qty-input');
      const price = row.querySelector('.order-line-price-input');
      const pounds = qty && qty.value !== '' ? Number(qty.value) : Number(line.quantity_lb);
      const amount = orderLineAmount(line, pounds, price ? (price.value === '' ? null : price.value) : line.case_price);
      if (cell) cell.textContent = orderMoney(amount);
      add(amount);
    }
    for (const el of container.querySelectorAll('.order-new-line')) {
      const quantity = Number(el.querySelector('.order-new-qty')?.value);
      const priceText = el.querySelector('.order-new-price')?.value ?? '';
      const amount = el._flProduct && priceText !== '' && Number(priceText) >= 0 && Number.isFinite(quantity) && quantity > 0 ? halfUpCents(quantity, Number(priceText)) : null;
      const out = el.querySelector('.order-new-amount'); if (out) out.textContent = amount == null ? '' : 'Amount ' + orderMoney(amount);
      add(amount);
    }
    const target = container.querySelector('[data-edit-total]');
    if (target) target.textContent = priced ? orderMoney(roundCents(total)) : 'no prices';
  }

  // One added product: search FL's product list (the same /resolve the Office page uses), choose,
  // then quantity, unit and price. A line entered in pounds is priced per pound, in cases per case.
  function addOrderNewLine(container, recalc) {
    const host = container.querySelector('.order-new-lines');
    if (!host) return;
    const el = document.createElement('div');
    el.className = 'order-new-line';
    el.innerHTML = '<div class="order-new-product"><label class="order-edit-field">Product <input type="text" class="order-new-product-query" autocomplete="off" aria-label="Product to add"></label> <button type="button" class="btn-sm order-new-product-search">Find</button><div class="order-new-product-options" role="list"></div><p class="order-new-product-selected" role="status"></p></div>' +
      '<label class="order-edit-field">Quantity <input type="number" class="order-new-qty" min="0" step="any" aria-label="Quantity to add"></label>' +
      '<label class="order-edit-field">Unit <select class="order-new-unit" aria-label="Unit"><option value="cases">cases</option><option value="lb">lb</option><option value="each">each (service)</option></select></label>' +
      '<label class="order-edit-field">Price <input type="number" class="order-new-price" min="0" step="0.01" aria-label="Price for the added line"> <span class="order-new-basis">per case</span></label>' +
      '<span class="order-new-amount"></span> <button type="button" class="btn-sm order-new-remove">Remove</button>';
    host.appendChild(el);
    const query = el.querySelector('.order-new-product-query');
    const options = el.querySelector('.order-new-product-options');
    const selected = el.querySelector('.order-new-product-selected');
    const unit = el.querySelector('.order-new-unit');
    const basis = () => { el.querySelector('.order-new-basis').textContent = { cases: 'per case', lb: 'per lb', each: 'per unit' }[unit.value] || ''; };
    let generation = 0;
    const find = async () => {
      const text = query.value.trim(); if (!text) return;
      const mine = ++generation;
      options.textContent = 'Searching…';
      try {
        const result = await fetchSalesAPI('/resolve', { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ kind: 'product', query: text, context: { action: 'order', group: 'office' }, limit: 8 }) });
        if (mine !== generation || !el.isConnected) return;
        const rows = (result.candidates && result.candidates.length ? result.candidates : result.match ? [result.match] : []).filter(Boolean);
        options.innerHTML = '';
        if (!rows.length) { options.textContent = 'No product found. Try another name or code.'; return; }
        for (const row of rows) {
          const b = document.createElement('button'); b.type = 'button'; b.className = 'btn-sm order-new-product-option'; b.setAttribute('role', 'listitem');
          b.textContent = (row.label || row.name) + (row.odoo_code ? ' · ' + row.odoo_code : '');
          b.addEventListener('click', () => {
            el._flProduct = row; options.innerHTML = ''; query.value = row.label || row.name;
            selected.textContent = 'Selected: ' + (row.label || row.name) + (Number(row.case_size_lb) > 0 ? ` (${SOList.number(Number(row.case_size_lb), 'pallets')} lb per case)` : '');
            unit.value = Number(row.case_size_lb) > 0 ? 'cases' : 'lb'; basis(); recalc();
          });
          options.appendChild(b);
        }
      } catch (e) { if (mine === generation) options.textContent = 'Search failed: ' + parseApiErrorMessage(e); }
    };
    el.querySelector('.order-new-product-search').addEventListener('click', find);
    query.addEventListener('keydown', event => { if (event.key === 'Enter') { event.preventDefault(); find(); } });
    query.addEventListener('input', () => { el._flProduct = null; selected.textContent = ''; recalc(); });
    unit.addEventListener('change', basis);
    el.querySelector('.order-new-remove').addEventListener('click', () => { el.remove(); recalc(); });
    query.focus();
  }

  function bindOrderDetailEditControls(container) {
    const editBtn = container.querySelector('.order-edit-toggle-btn');
    if (editBtn) {
      editBtn.addEventListener('click', () => {
        state.orderDetailEditMode = true;
        renderOrderDetail(state.currentOrderDetail, container, true);
        const first = container.querySelector('.order-line-cases-input') || container.querySelector('.order-line-qty-input') || container.querySelector('.order-edit-input');
        if (first) first.focus();
      });
    }
    const cancelBtn = container.querySelector('.order-cancel-edit-btn');
    if (cancelBtn) {
      cancelBtn.addEventListener('click', () => {
        if (state.orderEditSaving) return;
        state.orderDetailEditMode = false;
        renderOrderDetail(state.currentOrderDetail, container, false);
      });
    }
    const saveBtn = container.querySelector('.order-save-btn');
    if (saveBtn) {
      const order = state.currentOrderDetail;
      globalThis.FLLayout?.work?.watch(saveBtn, () =>
        container.querySelectorAll('.order-new-line, .order-line-edit-row.is-cancelling').length);
      const recalc = () => recalcOrderEditTotals(container, order);
      container.querySelectorAll('.order-line-cancel-btn').forEach(btn => btn.addEventListener('click', () => {
        const row = container.querySelector(`tr.order-line-edit-row[data-line-id="${CSS.escape(btn.dataset.lineId)}"]`);
        const reasonRow = container.querySelector(`tr.order-line-cancel-row[data-line-id="${CSS.escape(btn.dataset.lineId)}"]`);
        if (!row || !reasonRow) return;
        row.dataset.cancelling = '1'; row.classList.add('is-cancelling'); reasonRow.classList.remove('hidden'); btn.hidden = true;
        row.querySelectorAll('input.order-edit-input').forEach(input => { input.disabled = true; });
        reasonRow.querySelector('.order-line-cancel-reason')?.focus(); recalc();
      }));
      container.querySelectorAll('.order-line-keep-btn').forEach(btn => btn.addEventListener('click', () => {
        const row = container.querySelector(`tr.order-line-edit-row[data-line-id="${CSS.escape(btn.dataset.lineId)}"]`);
        const reasonRow = btn.closest('tr');
        if (!row) return;
        delete row.dataset.cancelling; row.classList.remove('is-cancelling'); reasonRow.classList.add('hidden');
        reasonRow.querySelector('.order-line-cancel-reason').value = '';
        row.querySelectorAll('input.order-edit-input').forEach(input => { input.disabled = input.classList.contains('order-line-price-input') && Boolean(input.title); });
        const cancelBtn = row.querySelector('.order-line-cancel-btn'); if (cancelBtn) { cancelBtn.hidden = false; cancelBtn.focus(); }
        recalc();
      }));
      const addBtn = container.querySelector('.order-add-line-btn');
      if (addBtn) addBtn.addEventListener('click', () => addOrderNewLine(container, recalc));
      container.addEventListener('input', event => { if (event.target.closest('tr.order-line-edit-row, .order-new-line')) recalc(); });
      container.addEventListener('change', event => { if (event.target.closest('.order-new-line')) recalc(); });
      saveBtn.addEventListener('click', () => saveOrderEdits(container));
      // Enter in a quantity, price or date field saves; Enter in the notes box stays a new line.
      container.querySelectorAll('.order-line-cases-input, .order-line-qty-input').forEach(input => input.addEventListener('input', () => {
        syncOrderLineQuantity(input.closest('tr'), input);
        syncOrderLineDrops(container, order);
      }));
      container.querySelectorAll('input.order-edit-input').forEach(input => input.addEventListener('keydown', event => {
        if (event.key === 'Enter') { event.preventDefault(); saveOrderEdits(container); }
      }));
    }
  }

  function allocationSourceLabel(source) {
    return {
      manual: 'Manual',
      staged_lot: 'Staged lot',
      auto_fifo: 'Auto FIFO'
    }[source] || source || 'Unknown';
  }

  function allocationStatusLabel(allocation) {
    const status = allocation.effective_status || allocation.status || 'unknown';
    if (status === 'released' && allocation.status === 'active' && allocation.expires_at) return 'Expired';
    return status.replaceAll('_', ' ');
  }

  function allocationExpiryText(expiresAt) {
    if (!expiresAt) return 'No expiry';
    const expiry = new Date(expiresAt);
    if (Number.isNaN(expiry.getTime())) return 'Expiry unavailable';
    const remainingMs = expiry.getTime() - Date.now();
    if (remainingMs <= 0) return 'Expired';
    const totalMinutes = Math.ceil(remainingMs / 60000);
    const hours = Math.floor(totalMinutes / 60);
    const minutes = totalMinutes % 60;
    if (hours >= 24) return `${SOList.number(Math.floor(hours / 24))}d ${SOList.number(hours % 24)}h remaining`;
    if (hours > 0) return `${SOList.number(hours)}h ${SOList.number(minutes)}m remaining`;
    return `${SOList.number(minutes)}m remaining`;
  }

  function allocatableOrderLines(order) {
    return (order.lines || []).filter(line => {
      const readiness = line.readiness || {};
      return readiness.ordered_lb != null && !['fulfilled', 'cancelled'].includes(line.line_status) && Number(readiness.remaining_lb || 0) > 0.0001;
    });
  }

  function renderAllocationSection(order) {
    const payload = state.currentOrderAllocations || { allocations: [] };
    const allocations = payload.allocations || [];
    // Nothing is set aside for an order before picking (B12): the card only shows while an old reservation is still active.
    if (!allocations.some(allocation => (allocation.effective_status || allocation.status) === 'active')) return '';
    const lines = allocatableOrderLines(order);
    let html = '<section class="order-allocation-card">';
    html += '<div class="order-section-heading"><div><h3>Reservations</h3><p>Allocations reserve finished goods for this order. They do not move, ship, or adjust physical inventory.</p></div></div>';

    if (order.state === 'open' && lines.length) {
      html += '<form class="allocation-form" novalidate>';
      html += '<label>Order line<select class="allocation-line-select">' + lines.map(line => {
        const readiness = line.readiness || {};
        return `<option value="${escAttr(line.line_id)}">${escHtml(line.sku || '')}${line.sku ? ' · ' : ''}${escHtml(line.product || line.name || 'Line')} · ${SOList.number(readiness.unallocated_need_lb || 0)} lb unallocated</option>`;
      }).join('') + '</select></label>';
      html += '<label>Method<select class="allocation-mode-select"><option value="manual_sku">Manual · SKU level</option><option value="manual_lot">Manual · specific lot</option><option value="auto_fifo">Auto FIFO · earliest stock first</option></select></label>';
      html += '<label class="allocation-quantity-field">Quantity (lb)<input class="allocation-quantity-input" type="number" min="0.0001" step="0.0001" inputmode="decimal" required></label>';
      html += '<label class="allocation-lot-field hidden">Lot<select class="allocation-lot-select"><option value="">Choose a lot…</option></select><span class="allocation-field-hint">Only positive on-hand lots for the selected product are shown.</span><span class="allocation-lot-limit-warning hidden" role="status">Lot list may be incomplete — only the first 500 inventory lots were loaded.</span></label>';
      html += '<label class="allocation-note-field">Note (optional)<input class="allocation-note-input" type="text" maxlength="500" placeholder="Why this stock is reserved"></label>';
      html += '<div class="allocation-form-actions"><button type="submit" class="btn-refresh allocation-submit-btn">Allocate</button><span class="allocation-form-note">Auto FIFO reserves stock first in, first out. Each reservation shows its recorded expiry.</span></div>';
      html += '</form>';
    } else {
      html += '<div class="allocation-form-unavailable">Allocation controls are available only for open physical lines with effective remaining demand.</div>';
    }
    html += '<div class="allocation-feedback" role="status" aria-live="polite"></div>';

    if (!allocations.length) {
      html += '<div class="allocation-empty">No allocation history for this order.</div>';
    } else {
      html += '<div class="allocation-table-wrap"><table class="allocation-table"><thead><tr><th>Product / line</th><th>Level</th><th class="num">Reserved lb</th><th>Source</th><th>Reservation state</th><th>Actions</th></tr></thead><tbody>';
      for (const allocation of allocations) {
        const effectiveStatus = allocation.effective_status || allocation.status;
        const active = effectiveStatus === 'active';
        const product = [allocation.sku, allocation.product_name].filter(Boolean).join(' · ') || 'Product not recorded';
        const level = allocation.lot_id ? allocation.lot_code || 'Lot ' + SOList.number(allocation.lot_id) : 'SKU level';
        const source = allocationSourceLabel(allocation.source);
        const expiry = allocation.expires_at ? SOList.stamp(allocation.expires_at) : 'No expiry recorded';
        const stateContent = SOList.paragraph(`Reserved ${SOList.number(allocation.quantity_lb)} lb for line ${SOList.number(allocation.sales_order_line_id)}.`) + SOList.paragraph(expiry) + (allocation.release_reason ? SOList.paragraph(allocation.release_reason.replaceAll('_', ' ')) : '');
        html += `<tr class="allocation-row allocation-status-${escAttr(effectiveStatus || 'unknown')}">`;
        html += `<td>${SOList.trigger('reservation-product-' + allocation.id, escHtml(product), 'The order line supported by this stock reservation.', SOList.paragraph('Line ' + SOList.number(allocation.sales_order_line_id)), 'so-reservation-product')}</td>`;
        html += `<td>${escHtml(level)}</td><td class="num">${SOList.number(allocation.quantity_lb)} lb</td>`;
        html += `<td>${SOList.trigger('reservation-source-' + allocation.id, escHtml(source), 'How this stock was reserved for the order.', SOList.paragraph(allocation.source === 'auto_fifo' ? 'The earliest available stock was selected first.' : allocation.lot_id ? 'This reservation is tied to a specific lot.' : 'This reservation can use any eligible lot.'), 'so-reservation-source')}</td>`;
        html += `<td>${SOList.trigger('reservation-state-' + allocation.id, escHtml(allocationStatusLabel(allocation)), 'Whether this stock reservation is still held for the order.', stateContent, 'so-reservation-state')}${allocation.expires_at ? `<span class="allocation-expiry" data-expires-at="${escAttr(allocation.expires_at)}">${escHtml(allocationExpiryText(allocation.expires_at))}</span>` : ''}</td>`;
        html += `<td>${active && order.state === 'open' ? `<button type="button" class="btn-sm allocation-release-btn" data-allocation-id="${allocation.id}" data-quantity="${escAttr(allocation.quantity_lb)}">Release</button>` : ''}</td></tr>`;
      }
      html += '</tbody></table></div>';
    }
    html += '</section>';
    return html;
  }

  function renderShippingPreviewSection(order) {
    if (order.state !== 'open') return '';
    return '<a data-fl-write-ui class="btn-secondary" href="' + FLReceipts.page('entry.html', {action:'ship',order:order.order_id}) + '">Record shipment — BOL + photo</a><section class="order-preview-card"><div class="order-section-heading"><div><h3>Shipping capacity preview</h3><p>Shows the quantity available to ship now. Previewing does not record a shipment.</p></div><button type="button" class="btn-secondary order-preview-btn">Preview all remaining lines</button></div><div class="order-ship-preview-results" aria-live="polite"></div></section>';
  }

  function setAllocationFeedback(container, message, kind = 'error') {
    const feedback = container.querySelector('.allocation-feedback');
    if (!feedback) return;
    feedback.textContent = message || '';
    feedback.className = 'allocation-feedback';
    if (message) feedback.classList.add(kind);
  }

  function allocationErrorMessage(error) {
    const detail = apiErrorDetail(error) || {};
    const code = detail.error_code || detail.code;
    if (code === 'OVER_ALLOCATION') {
      const coverable = Number(detail.coverable_lb || 0);
      return `Only ${SOList.number(coverable)} lb is coverable. Reduce the request to ${SOList.number(coverable)} lb or release a competing reservation.`;
    }
    if (code === 'LOT_PRODUCT_MISMATCH') return 'That lot belongs to a different product. Choose a lot listed for this line.';
    if (code === 'ALLOCATION_NOT_ACTIVE') return 'That reservation is no longer active. Refresh the order before trying again.';
    if (code === 'INVALID_AUTO_FIFO_REQUEST') return 'Auto FIFO chooses its own lots. Clear the manual lot selection and try again.';
    return parseApiErrorMessage(error);
  }

  async function loadAllocationInventory() {
    if (state.allocationInventory) return state.allocationInventory;
    if (!state.allocationInventoryPromise) {
      state.allocationInventoryPromise = fetchSalesAPI('/inventory/current?limit=' + ALLOCATION_INVENTORY_LIMIT)
        .then(data => {
          state.allocationInventory = data.inventory || [];
          state.allocationInventoryMayBeIncomplete = state.allocationInventory.length === ALLOCATION_INVENTORY_LIMIT;
          return state.allocationInventory;
        })
        .finally(() => { state.allocationInventoryPromise = null; });
    }
    return state.allocationInventoryPromise;
  }

  async function populateAllocationLots(container) {
    const lineSelect = container.querySelector('.allocation-line-select');
    const lotSelect = container.querySelector('.allocation-lot-select');
    const limitWarning = container.querySelector('.allocation-lot-limit-warning');
    if (!lineSelect || !lotSelect) return;
    const requestedLineId = lineSelect.value;
    const line = (state.currentOrderDetail.lines || []).find(item => String(item.line_id) === requestedLineId);
    lotSelect.disabled = true;
    lotSelect.innerHTML = '<option value="">Loading lots…</option>';
    try {
      const inventory = await loadAllocationInventory();
      if (lineSelect.value !== requestedLineId) return;
      const lots = inventory.filter(item => item.product_name === (line && (line.product || line.name)) && Number(item.quantity_on_hand || 0) > 0.0001);
      if (limitWarning) limitWarning.classList.toggle('hidden', !state.allocationInventoryMayBeIncomplete);
      lotSelect.innerHTML = '<option value="">Choose a lot…</option>' + lots.map(lot =>
        `<option value="${escAttr(lot.lot_id)}">${escHtml(lot.lot_code)} · ${SOList.number(lot.quantity_on_hand)} lb on hand</option>`
      ).join('');
      if (!lots.length) {
        lotSelect.innerHTML = state.allocationInventoryMayBeIncomplete
          ? '<option value="">No matching lots in the loaded results</option>'
          : '<option value="">No positive on-hand lots found</option>';
      }
    } catch (error) {
      lotSelect.innerHTML = '<option value="">Unable to load lots</option>';
      setAllocationFeedback(container, 'Unable to load lot choices: ' + parseApiErrorMessage(error));
    } finally {
      lotSelect.disabled = false;
    }
  }

  function updateAllocationForm(container) {
    const mode = container.querySelector('.allocation-mode-select');
    const lineSelect = container.querySelector('.allocation-line-select');
    const quantityInput = container.querySelector('.allocation-quantity-input');
    const lotField = container.querySelector('.allocation-lot-field');
    if (!mode || !lineSelect || !quantityInput || !lotField) return;
    const line = (state.currentOrderDetail.lines || []).find(item => String(item.line_id) === lineSelect.value);
    const need = Number((line && line.readiness && line.readiness.unallocated_need_lb) || 0);
    quantityInput.value = need > 0 ? String(need) : '';
    quantityInput.required = mode.value !== 'auto_fifo';
    lotField.classList.toggle('hidden', mode.value !== 'manual_lot');
    if (mode.value === 'manual_lot') populateAllocationLots(container);
  }

  async function submitAllocation(container, form) {
    const mode = form.querySelector('.allocation-mode-select').value;
    const lineId = Number(form.querySelector('.allocation-line-select').value);
    const quantityRaw = form.querySelector('.allocation-quantity-input').value.trim();
    const quantity = quantityRaw === '' ? null : Number(quantityRaw);
    const lotRaw = form.querySelector('.allocation-lot-select').value;
    const note = form.querySelector('.allocation-note-input').value.trim();
    if (mode !== 'auto_fifo' && (!Number.isFinite(quantity) || quantity <= 0)) {
      setAllocationFeedback(container, 'Enter a quantity greater than zero.');
      return;
    }
    if (mode === 'manual_lot' && !lotRaw) {
      setAllocationFeedback(container, 'Choose a lot for a manual lot-level reservation.');
      return;
    }
    const payload = {
      mode: mode === 'auto_fifo' ? 'auto_fifo' : 'manual',
      line_id: lineId
    };
    if (quantity != null) payload.quantity_lb = quantity;
    if (mode === 'manual_lot') payload.lot_id = Number(lotRaw);
    if (mode === 'manual_sku') payload.source = 'manual';
    if (note) payload.note = note;

    const button = form.querySelector('.allocation-submit-btn');
    button.disabled = true;
    setAllocationFeedback(container, '');
    try {
      await fetchSalesAPI('/sales/orders/' + state.currentOrderDetail.order_id + '/allocations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
    } catch (error) {
      setAllocationFeedback(container, allocationErrorMessage(error));
      button.disabled = false;
      return;
    }
    const successMessage = mode === 'auto_fifo' ? 'Auto-FIFO reservation created.' : 'Reservation created.';
    setAllocationFeedback(container, successMessage, 'success');
    try {
      await refreshOrderDetail(state.currentOrderDetail.order_id, successMessage);
    } catch (_) {
      setAllocationFeedback(container, 'Saved — refresh to see updated state', 'warning');
      button.disabled = false;
    }
  }

  async function releaseAllocation(container, button) {
    const allocationId = button.dataset.allocationId;
    const quantity = button.dataset.quantity;
    if (!window.confirm(`Release this ${SOList.number(quantity)} lb reservation? This makes it available to other orders but does not move physical inventory.`)) return;
    button.disabled = true;
    setAllocationFeedback(container, '');
    try {
      await fetchSalesAPI('/sales/orders/' + state.currentOrderDetail.order_id + '/allocations/' + allocationId + '/release', { method: 'POST' });
    } catch (error) {
      setAllocationFeedback(container, allocationErrorMessage(error));
      button.disabled = false;
      return;
    }
    setAllocationFeedback(container, 'Reservation released.', 'success');
    try {
      await refreshOrderDetail(state.currentOrderDetail.order_id, 'Reservation released.');
    } catch (_) {
      setAllocationFeedback(container, 'Saved — refresh to see updated state', 'warning');
      button.disabled = false;
    }
  }

  function renderShippingPreview(preview) {
    let html = '<div class="preview-lines">';
    for (const line of (preview.lines || [])) {
      const owners = (line.reserved_by_orders || []).map(item => `${item.order_number} (${SOList.number(item.quantity_lb)} lb)`).join(', ');
      const unit = line.is_service ? 'units' : 'lb';
      const requested = Number(line.requested_ship_lb);
      const available = Number(line.can_ship_lb);
      html += '<div class="preview-line">';
      html += `<div class="preview-line-main"><strong>${escHtml(line.product)}</strong><span>Requested ${SOList.number(requested)} ${unit} · Can ship ${SOList.number(available)} ${unit}</span></div>`;
      if (!line.is_service) html += `<div class="preview-reservations">Reserved for other orders: ${SOList.number(line.reserved_others_lb || 0)} lb${owners ? ` · ${escHtml(owners)}` : ''}</div>`;
      if (Number.isFinite(requested) && Number.isFinite(available) && available < requested) html += `<p class="preview-general-warning">Short ${SOList.number(requested - available)} ${unit} for this request.</p>`;
      const warning = line.allocation_warning;
      if (warning) {
        const taken = Number(warning.reserved_taken_lb || 0);
        const reserved = Number(warning.reserved_others_lb ?? line.reserved_others_lb ?? 0);
        const copy = warning.warning_code === 'STOCK_ALLOCATED'
          ? taken > 0
            ? `This request would use ${SOList.number(taken)} lb reserved for other orders. Shipping is blocked until the request is reduced or those reservations are released.`
            : `${SOList.number(reserved)} lb is reserved for other orders. This preview uses available stock; requesting more may be blocked.`
          : warning.warning_code === 'RESERVED_STOCK_OBSERVE_ONLY'
            ? `This request would use ${SOList.number(taken)} lb reserved for other orders. This advisory does not prevent shipping.`
            : 'Review reservations before shipping this line.';
        html += `<div class="preview-allocation-warning"><strong>Reservation review</strong><span>${escHtml(copy)}</span></div>`;
      }
      html += '</div>';
    }
    return html + '</div>';
  }

  async function previewOrderShipping(container, button) {
    const results = container.querySelector('.order-ship-preview-results');
    button.disabled = true;
    results.innerHTML = '<div class="loading-indicator">Loading shipping preview…</div>';
    try {
      const preview = await fetchSalesAPI('/sales/orders/' + state.currentOrderDetail.order_id + '/ship/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ship_all: true })
      });
      results.innerHTML = renderShippingPreview(preview);
    } catch (error) {
      results.innerHTML = `<div class="preview-general-warning">Preview failed: ${escHtml(parseApiErrorMessage(error))}</div>`;
    } finally {
      button.disabled = false;
    }
  }

  function updateAllocationCountdowns(container) {
    container.querySelectorAll('.allocation-expiry[data-expires-at]').forEach(el => {
      el.textContent = allocationExpiryText(el.dataset.expiresAt);
    });
  }

  function bindAllocationControls(container) {
    const form = container.querySelector('.allocation-form');
    if (form) {
      form.querySelector('.allocation-line-select').addEventListener('change', () => updateAllocationForm(container));
      form.querySelector('.allocation-mode-select').addEventListener('change', () => updateAllocationForm(container));
      form.addEventListener('submit', event => {
        event.preventDefault();
        submitAllocation(container, form);
      });
      updateAllocationForm(container);
    }
    container.querySelectorAll('.allocation-release-btn').forEach(button => {
      button.addEventListener('click', () => releaseAllocation(container, button));
    });
    const previewButton = container.querySelector('.order-preview-btn');
    if (previewButton) previewButton.addEventListener('click', () => previewOrderShipping(container, previewButton));
    clearInterval(state.allocationCountdownTimer);
    updateAllocationCountdowns(container);
    state.allocationCountdownTimer = setInterval(() => updateAllocationCountdowns(container), 60000);
  }

  function orderDetailFlag(order) {
    const key = String(order.order_id);
    const cached = state.ordersData.find(item => String(item.order_id) === key);
    const metadata = Object.prototype.hasOwnProperty.call(order, 'ready_note')
      ? { ready_at: order.ready_at, ready_by: order.ready_by, note: order.ready_note }
      : cached && Object.prototype.hasOwnProperty.call(cached, 'note') ? cached : state.orderReadyFlags.get(key);
    if (metadata) state.orderReadyFlags.set(key, { ready_at: metadata.ready_at, ready_by: metadata.ready_by, note: metadata.note });
    return { ready: Boolean(order.ready ?? order.floor_ready ?? cached?.ready), ready_at: metadata?.ready_at, ready_by: metadata?.ready_by, note: metadata?.note, metadataKnown: Boolean(metadata) };
  }

  async function ensureOrderDetailFlag(order, options = {}) {
    const flag = orderDetailFlag(order);
    if (flag.metadataKnown) return flag;
    const params = new URLSearchParams({ state: order.state, limit: '200' });
    if (order.customer) params.set('customer', order.customer);
    const result = await fetchSalesAPI('/sales/orders?' + params, options);
    const match = (result.orders || []).find(item => String(item.order_id) === String(order.order_id));
    // The detail endpoint omits the floor note. A missing record in the bounded
    // list is not a known empty note: never send a write that would erase it.
    if (!match || !Object.prototype.hasOwnProperty.call(match, 'note')) {
      const error = new Error('Ready details unavailable');
      error.code = 'READY_DETAILS_UNAVAILABLE';
      throw error;
    }
    state.orderReadyFlags.set(String(order.order_id), { ready_at: match.ready_at, ready_by: match.ready_by, note: match.note });
    return orderDetailFlag(order);
  }

  function orderDetailShipDate(order) {
    if (!order.requested_ship_date) return 'Ship-by date not set';
    const today = new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
    const days = Math.round((Date.parse(order.requested_ship_date + 'T12:00:00Z') - Date.parse(today + 'T12:00:00Z')) / 86400000);
    const relative = days < 0 ? `${SOList.number(-days)} ${days === -1 ? 'day' : 'days'} ${order.state === 'open' && order.fulfillment !== 'shipped' && !order.nothing_to_ship ? 'overdue' : 'ago'}` : days === 0 ? 'today' : `in ${SOList.number(days)} ${days === 1 ? 'day' : 'days'}`;
    return `${escHtml(SOList.date(order.requested_ship_date))} <span class="so-relative">${relative}</span>`;
  }

  const PACKING_SLIP_LOCKED = 'This order goes out short and the office has not chosen "Ship as it is" yet. Nothing can be printed until then. Luz or Michael choose it on the Pallets page.';
  // The slip needs the signed-in person's session, which FL.fetchWithTimeout
  // attaches to GET requests; the PDF is opened from memory, never via a key in a URL.
  const SLIP_NOT_RECORDED = 'The packing slip opened, but FL could not record this print. Print it again in a moment.';
  async function openPackingSlip(order, button, container) {
    const slipWindow = window.open('', '_blank');
    button.disabled = true;
    setOrderDetailMessage(container, '');
    try {
      const response = await FL.fetchWithTimeout(SALES_API_BASE + '/sales/orders/' + encodeURIComponent(order.order_id) + '/packing-slip', { headers: { 'X-API-Key': await FLDashboard.key() }, timeoutMs: 30000 });
      // 409: FL refuses the slip of a "Ready, short" order until the office chose "ship as it is" (card B65).
      if (response.status === 409) throw Object.assign(new Error('Packing slip locked'), { status: 409, locked: true });
      if (!response.ok) throw Object.assign(new Error('Packing slip unavailable'), { status: response.status });
      const url = URL.createObjectURL(await response.blob());
      if (slipWindow) slipWindow.location.href = url; else location.assign(url);
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      // Card B69: FL recorded this print, so the page is read again and the slip's line says it is printed.
      // Not while the order is being edited (a fresh read would drop what was typed). The slip is open whatever this read does.
      if (order.papers && !state.orderDetailEditMode) await refreshOrderDetail(order.order_id).catch(() => {});
      // FL says when the slip opened without its print record (`X-FL-Paper-Recorded: no`): it is not a reprint on
      // record, so the page says so and the slip's line above still asks for it. Said after the fresh read.
      if (response.headers.get('X-FL-Paper-Recorded') === 'no') setOrderDetailMessage(document.getElementById('order-detail-container') || container, SLIP_NOT_RECORDED, 'error');
    } catch (error) {
      slipWindow?.close();
      setOrderDetailMessage(container, error.locked ? PACKING_SLIP_LOCKED : 'Couldn’t open the packing slip. Please try again.', 'error');
    } finally {
      button.disabled = false;
    }
  }

  // The bill of lading (card B29, migration 133): the carrier's name is typed in a small form on the page, FL
  // records the print (version, who, when) and answers with the PDF: two copies, one line per pallet, no lots.
  // The same click sent again after a lost answer (also one whose PDF did not finish arriving) keeps its number,
  // so it is one print on record; a refusal, another carrier or another order gets a new number.
  let billRequest = null;
  // The customer has no address on file (FL says so in `ship_to_missing`): the bill still prints, with a line to write it on.
  const SHIP_TO_MISSING = 'This customer has no address on file. Write the delivery address on both copies by hand, and tell the office to add the address to the customer’s record. Then print again.';
  async function printBillOfLading(order, form, container) {
    const input = form.querySelector('.so-bill-carrier'), button = form.querySelector('.so-bill-print');
    const carrier = input.value.trim().replace(/\s+/g, ' ');
    if (!carrier) {
      setOrderDetailMessage(container, 'Type the carrier’s name. Nothing was printed.', 'error');
      input.focus();
      return;
    }
    const sheet = window.open('', '_blank');
    button.disabled = true;
    setOrderDetailMessage(container, '');
    if (!billRequest || billRequest.orderId !== order.order_id || billRequest.carrier !== carrier) {
      billRequest = { orderId: order.order_id, carrier, key: window.crypto?.randomUUID?.() || 'bol-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 12) };
    }
    try {
      const response = await FL.fetchWithTimeout(SALES_API_BASE + '/sales/orders/' + encodeURIComponent(order.order_id) + '/bill-of-lading', {
        method: 'POST', headers: { 'X-API-Key': await FLDashboard.key(), 'Content-Type': 'application/json' },
        body: JSON.stringify({ carrier, client_request_id: billRequest.key }), timeoutMs: 30000 });
      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        if (response.status < 500) billRequest = null;
        throw Object.assign(new Error('Bill of lading refused'), { status: response.status, refusal: payload?.detail?.message });
      }
      // The number is kept until the PDF itself has arrived and is open: if the body is lost on the way, the
      // next click sends the same number and FL answers with the same record, not with another version.
      const url = URL.createObjectURL(await response.blob());
      if (sheet) sheet.location.href = url; else location.assign(url);
      billRequest = null;
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      // The page is read again, so "Papers printed" shows this print. The bill is open whatever that read does.
      // No address on file: the bill printed with a line to write it on, and the page says so again after the print.
      const opened = order.ship_to_missing ? 'Bill of lading opened: two copies. ' + SHIP_TO_MISSING : 'Bill of lading opened: two copies, one for CNS and one for the driver.';
      await refreshOrderDetail(order.order_id, opened).catch(() => {
        form.hidden = true;
        setOrderDetailMessage(container, opened, order.ship_to_missing ? 'error' : 'success');
      });
    } catch (error) {
      sheet?.close();
      setOrderDetailMessage(container, typeof error.refusal === 'string' ? error.refusal : 'Couldn’t open the bill of lading. Nothing was printed. Please try again.', 'error');
    } finally {
      button.disabled = false;
    }
  }

  function bindBillOfLading(container, order) {
    const open = container.querySelector('.so-bill-btn'), form = container.querySelector('.so-bill-form');
    if (!open || !form) return;
    open.addEventListener('click', () => {
      form.hidden = !form.hidden;
      open.setAttribute('aria-expanded', String(!form.hidden));
      if (!form.hidden) form.querySelector('.so-bill-carrier').focus();
    });
    form.querySelector('.so-bill-cancel').addEventListener('click', () => { form.hidden = true; open.setAttribute('aria-expanded', 'false'); open.focus(); });
    form.addEventListener('submit', event => { event.preventDefault(); printBillOfLading(order, form, container); });
  }

  // Card B69: one line for each paper, as FL says it is: not printed yet, printed (when, by whom, which version),
  // or changed since printing ("Print it again."). When FL says the order is Ready and a paper is waiting, the
  // words "Ready. Print the packing slip and the bill of lading." stand above them, right under the two print
  // buttons. Nothing is shown while migration 133 is off or for an order that is not open (FL sends no state).
  function renderPaperState(data) {
    const papers = data.papers;
    if (!papers || typeof papers !== 'object') return '';
    const names = { packing_slip: 'Packing slip', bill_of_lading: 'Bill of lading' };
    const words = (name, paper) => paper.state === 'none' ? names[name] + ': nothing to print, no pallet is on the floor.'
      : paper.state === 'never' ? names[name] + ': not printed yet.'
      : paper.state === 'changed' ? names[name] + ': the order changed after printing. Print it again.'
      : names[name] + ': printed ' + SOList.stamp(paper.printed_at) + ' by ' + (paper.printed_by || 'name not recorded') + ', version ' + paper.version + '.';
    let html = `<div class="so-paper-state${data.papers_prompt ? ' so-paper-state-due' : ''}" role="status">`;
    // With no pallet on the floor there is no bill of lading to print: the words ask for the slip only.
    if (data.papers_prompt) html += '<strong class="so-papers-prompt">' + (papers.bill_of_lading?.state === 'none' ? 'Ready. Print the packing slip.' : 'Ready. Print the packing slip and the bill of lading.') + '</strong>';
    for (const name of ['packing_slip', 'bill_of_lading']) {
      const paper = papers[name];
      if (paper) html += `<span class="so-paper-line" data-paper="${escAttr(name)}" data-state="${escAttr(paper.state)}">${escHtml(words(name, paper))}</span>`;
    }
    if (data.papers_enforced && Object.values(papers).some(paper => paper && paper.state === 'changed')) {
      html += '<span class="so-paper-line so-papers-enforced">FL will not record the shipment until the changed papers are printed again.</span>';
    }
    return html + '</div>';
  }

  // "Papers printed" (card B29): every print of the bill of lading and of the packing slip that FL has on record.
  function renderPapersPrinted(data) {
    const PAPER_NAMES = { bill_of_lading: 'Bill of lading', packing_slip: 'Packing slip' };
    const papers = Array.isArray(data.papers_printed) ? data.papers_printed : [];
    if (!data.bill_of_lading_available && !papers.length) return '';
    let html = '<section class="order-notes-card so-papers-printed"><h3>Papers printed</h3>';
    if (!papers.length) return html + '<p class="so-papers-none">None yet.</p></section>';
    html += '<ul class="so-papers-list">';
    for (const paper of papers) {
      html += `<li data-document="${escAttr(paper.document)}"><strong>${escHtml(PAPER_NAMES[paper.document] || paper.document)}</strong> · version ${escHtml(paper.version)} · ${escHtml(SOList.stamp(paper.printed_at))} · ${escHtml(paper.printed_by || 'Name not recorded')}${paper.carrier ? ' · Carrier: ' + escHtml(paper.carrier) : ''}${Number(paper.copies) > 1 ? ' · ' + escHtml(paper.copies) + ' copies' : ''}</li>`;
    }
    return html + '</ul></section>';
  }

  // The pick sheet (pick-sheet.js) is built from a fresh read of the order, so a screen left open never prints old quantities.
  async function openPickSheet(order, button, container) {
    const sheet = window.open('', '_blank');
    button.disabled = true;
    setOrderDetailMessage(container, '');
    try {
      if (!sheet) throw Object.assign(new Error('blocked'), { pickSheet: 'Your browser blocked the pick sheet. Allow pop-ups for this page and press Pick sheet again.' });
      const fresh = await fetchSalesAPI('/sales/orders/' + encodeURIComponent(order.order_id));
      if (fresh.state !== 'open' || !FLPickSheet.rows(fresh).length) throw Object.assign(new Error('nothing to pick'), { pickSheet: 'Nothing is left to pick on this order.' });
      FLPickSheet.build(sheet.document, fresh);
      sheet.focus();
    } catch (error) {
      sheet?.close();
      setOrderDetailMessage(container, error.pickSheet || 'Couldn’t open the pick sheet. Please try again.', 'error');
    } finally {
      button.disabled = false;
    }
  }

  function bindOrderDetailActions(container, order) {
    const pickButton = container.querySelector('.so-pick-sheet-btn');
    pickButton?.addEventListener('click', () => openPickSheet(order, pickButton, container));
    const slipButton = container.querySelector('.so-packing-slip-btn');
    slipButton?.addEventListener('click', () => openPackingSlip(order, slipButton, container));
    bindBillOfLading(container, order);
    container.querySelectorAll('.so-detail-exit-action').forEach(button => button.addEventListener('click', () => {
      SOList.closeExplanation();
      SOListActions.open(order, {
        action: button.dataset.action, request: fetchSalesAPI, format: SOList.number, trigger: button,
        getFocusTarget: () => container.querySelector('.so-detail-exit-action'),
        onCommitted: async () => {
          await Promise.all([refreshOrderDetail(order.order_id, 'Order updated.'), refreshOrders()]);
        }
      });
    }));
    container.querySelectorAll('.so-related-order').forEach(link => link.addEventListener('click', event => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      SOList.closeExplanation();
      openOrderDetail(link.dataset.orderId);
    }));
    const checkbox = container.querySelector('.so-detail-ready-checkbox');
    checkbox?.addEventListener('change', async () => {
      const key = String(order.order_id);
      const flag = orderDetailFlag(order);
      if (order.state !== 'open' || state.orderReadyWrites.has(key)) { checkbox.checked = flag.ready; return; }
      const requestedReady = checkbox.checked;
      state.orderReadyWrites.add(key); state.orderReadyWriteCount = (state.orderReadyWriteCount || 0) + 1;
      checkbox.disabled = true;
      const restoreFocus = document.activeElement === checkbox;
      try {
        const metadata = await ensureOrderDetailFlag(order);
        const saved = await postOrderReady(order, requestedReady, metadata.note ?? null);
        if (!saved) { checkbox.checked = flag.ready; return; }
        Object.assign(order, { ready: Boolean(saved.ready), floor_ready: Boolean(saved.ready), ready_at: saved.ready_at, ready_by: saved.ready_by, ready_note: saved.note });
        updateCachedOrderReady(order.order_id, saved);
        await Promise.all([refreshOrderDetail(order.order_id, 'Ready to ship updated.'), refreshOrders()]);
      } catch (error) {
        checkbox.checked = flag.ready;
        setOrderDetailMessage(container, error.code === 'READY_DETAILS_UNAVAILABLE' ? 'The ready-to-ship note could not be loaded. Refresh the order before changing this mark.' : 'Ready to ship could not be confirmed. Refresh the order before trying again.', 'error');
      } finally {
        state.orderReadyWrites.delete(key);
        const replacement = container.querySelector('.so-detail-ready-checkbox');
        if (replacement) replacement.disabled = state.currentOrderDetail?.state !== 'open';
        if (restoreFocus && replacement && !replacement.disabled) replacement.focus({ preventScroll: true });
      }
    });
  }

  function renderOrderDetail(data, container, editMode = state.orderDetailEditMode, successMessage = '') {
    SOList.closeExplanation();
    const editableHeader = canEditOrderHeader(data);
    editMode = Boolean(editMode && canChangeOrder(data));
    const lines = data.lines || [];
    const physical = lines.filter(line => line.line_status !== 'cancelled' && !orderLineQuantities(line).service);
    const ordered = data.ordered_lb ?? physical.reduce((sum, line) => sum + orderLineQuantities(line).ordered, 0);
    const shipped = data.shipped_effective_lb ?? physical.reduce((sum, line) => sum + orderLineQuantities(line).shipped, 0);
    // The order answer carries the Ready mark with who, when, the note and where it came from (card B11), all
    // read together. This block uses only those; an older list answer is the fallback for an older server.
    const flag = Object.prototype.hasOwnProperty.call(data, 'ready_note')
      ? { ready: Boolean(data.ready), ready_at: data.ready_at, ready_by: data.ready_by, note: data.ready_note, metadataKnown: true }
      : orderDetailFlag(data);
    // Card B27: one status, in FL's words (`order_status`), in place of State and Fulfillment. The pounds
    // shipped stay beside it as a fact. An open order that is fully shipped reads Shipped and offers no Ready tick.
    const workLeft = SOList.workLeft(data);
    const shippedFact = SOList.shippedFact({ fulfillment: data.fulfillment, shipped_effective_lb: shipped, ordered_lb: ordered });
    const stateContent = (data.state_reason ? SOList.paragraph('Reason: ' + (SOList.reasons[data.state_reason] || data.state_reason.replaceAll('_', ' '))) : '') + SOList.paragraph(data.state_note || 'No note recorded.');
    // Card B11: when FL says Ready comes from the pallets (migration 130) there is no box to tick. The order shows
    // its state and the Pallets link; only a tick made by hand before the rule keeps its box, to untick.
    const readyByPallets = Boolean(data.ready_from_pallets);
    const readyOldTick = readyByPallets && flag.ready && !data.ready_source;
    const readyStamp = [flag.ready_by, flag.ready_at ? SOList.stamp(flag.ready_at) : ''].filter(Boolean).join(' · ');
    // Card B65: a "Ready, short" order waits for the office's "ship as it is" (migration 131); nothing is printed until then.
    const shortWaiting = data.state === 'open' && data.ready_source === 'pallets_short' && Boolean(data.short_waiting);
    const shortChosen = data.ready_source === 'pallets_short' ? data.short_approval : null;
    const shortAtDoor = data.state === 'open' && data.ready_source === 'pallets_short' && !shortWaiting && !shortChosen && Boolean(data.short_at_door);
    const shortOffice = shortWaiting ? SOList.paragraph('Waiting for the office: nothing can be printed until Luz or Michael chooses "Ship as it is" on the Pallets page.')
      : shortChosen ? SOList.paragraph('Ship as it is: chosen by ' + (shortChosen.by || 'the office') + (shortChosen.at ? ', ' + SOList.stamp(shortChosen.at) : '') + '. The papers can be printed.')
      // Owner, 2026-12-18: corrected at the door after the papers were printed. FL says so; nothing waits for the office.
      : shortAtDoor ? SOList.paragraph('Going out short, corrected at the door. No office step is needed.') : '';
    const readyWord = !readyByPallets || readyOldTick ? (flag.ready ? 'Marked' : 'Not marked') : SOList.isReady(data) ? SOList.statusWord(data) : 'Not ready';
    const readyFacts = !readyByPallets ? SOList.paragraph(flag.ready ? [flag.ready_by ? 'Marked by ' + flag.ready_by : 'Marked', flag.ready_at ? SOList.stamp(flag.ready_at) : ''].filter(Boolean).join(' · ') : 'Not marked')
      : readyOldTick ? SOList.paragraph(['Ticked by hand before Ready came from the pallets', readyStamp].filter(Boolean).join(' · ')) + SOList.paragraph('Untick to take it off. It cannot be ticked again by hand.')
      : data.ready_source === 'pallets_short' ? SOList.paragraph(flag.ready_by ? 'Going out short, confirmed by ' + flag.ready_by + ' on the Pallets page.' : 'Going out short, confirmed on the Pallets page.') + (flag.ready_at ? SOList.paragraph('Ready since ' + SOList.stamp(flag.ready_at)) : '') + shortOffice
      : flag.ready ? SOList.paragraph(['The pallets match the order', readyStamp].filter(Boolean).join(' · '))
      : SOList.paragraph('Not ready: the pallets do not match the order yet. Open Pallets and enter what is on each pallet.');
    const readyContent = readyFacts + (flag.note ? SOList.paragraph(flag.note) : '') + (!flag.metadataKnown ? SOList.paragraph('The recorded mark details could not be loaded. Changing the mark will try to load them again.') : '') + (data.state !== 'open' ? SOList.paragraph(readyByPallets && !readyOldTick ? 'Reopen the order to enter pallets.' : 'Reopen the order to change this mark.') : '');
    const readyExplanation = SOList.explanation('detail-ready-' + data.order_id, readyByPallets ? 'Ready comes from the pallets: an order is Ready when its pallet entry matches what it still has to ship, or when going out short is confirmed.' : 'Everything on this order is produced, packed, and staged for pickup.', readyContent);
    const level = ['critical', 'warning'].includes(data.health?.level) ? data.health.level : 'quiet';
    const healthLabel = level === 'critical' ? 'Critical' : level === 'warning' ? 'Warning' : 'Details';
    let html = '<article id="so-detail-content">';
    html += '<header class="order-detail-header so-case-summary"><div class="so-case-heading"><div>';
    html += `<h2 class="order-number">${escHtml(data.order_number || 'Sales order')}</h2>`;
    for (const link of data.balance_links || []) {
      const label = link.is_balance ? (globalThis.FLLayout?.t('Order for the remaining items','Pedido de artículos pendientes')??'Order for the remaining items / Pedido de artículos pendientes') : (globalThis.FLLayout?.t('Original order','Pedido original')??'Original order / Pedido original');
      const undone = link.undone ? (globalThis.FLLayout?.t(' · Split reversed','División anulada')??' · Split reversed / División anulada') : '';
      html += `<p class="order-customer">${label} · <a href="${escHtml(link.href)}">${escHtml(link.order_number)}</a>${link.external_order_reference?' · '+escHtml(link.external_order_reference):''}${undone}</p>`;
    }
    if (data.customer) html += `<p class="order-customer">${escHtml(SOList.orderName(data))}</p>`;
    html += '</div><div class="so-case-actions">';
    if (data.confirmation_available && orderGrant('update_order_header')) {
      html += '<a data-fl-write-ui class="btn-secondary" href="order-confirmation.html?order=' + encodeURIComponent(data.order_id) + '">'+(globalThis.FLLayout?.t('Confirmation email','Correo de confirmación')??'Confirmation email / Correo de confirmación')+'</a>';
    }
    // The "ready for pickup" email: only while the order is open, marked Ready and not fully shipped,
    // and not while a "Ready short" order waits for the office (nothing goes out until it chooses).
    if (data.confirmation_available && orderGrant('update_order_header') && data.state === 'open' && flag.ready && data.fulfillment !== 'shipped' && !shortWaiting) {
      html += '<a data-fl-write-ui class="btn-secondary" href="order-confirmation.html?kind=pickup&amp;order=' + encodeURIComponent(data.order_id) + '">'+(globalThis.FLLayout?.t('Ready for pickup email','Correo de listo para recoger')??'Ready for pickup email / Correo de listo para recoger')+'</a>';
    }
    if (data.state === 'open' && data.fulfillment !== 'shipped') html += '<button type="button" data-fl-write-ui class="btn-secondary so-pick-sheet-btn" title="Opens a sheet to print and tape to the pallet: products and quantities left to ship, no prices.">Pick sheet</button>';
    // Pallet entry (card B28): its own page; only a record, nothing ships from there. Shown only when FL says pallet
    // entry is on (`pallet_entry` in the order answer, migration 125): without it the Pallets page has nothing to show.
    if (data.state === 'open' && data.pallet_entry === true) html += `<a data-fl-write-ui class="btn-secondary so-pallets-link" href="pallets.html?order=${encodeURIComponent(data.order_id)}" title="What is on each pallet (product, label date, count), compared with this order.">Pallets</a>`;
    // While a "Ready, short" order waits for the office the slip is switched off, with the reason (FL refuses it anyway).
    if (data.state !== 'cancelled') html += `<button type="button" data-fl-write-ui class="btn-secondary so-packing-slip-btn"${shortWaiting ? ` disabled aria-describedby="so-slip-locked-${escAttr(data.order_id)}"` : ''} title="${shortWaiting ? escAttr(PACKING_SLIP_LOCKED) : 'Opens a printable PDF. Before shipping it lists the oldest lots first; after shipping, the lots actually shipped.'}">Packing slip</button>${shortWaiting ? `<span class="so-slip-locked" id="so-slip-locked-${escAttr(data.order_id)}">${escHtml(PACKING_SLIP_LOCKED)}</span>` : ''}`;
    // Bill of lading (card B29): only when FL says it is on and the order has a pallet on the floor to list. While a
    // "Ready, short" order waits for the office it is switched off with the slip's reason (FL refuses it anyway).
    const billOffered = data.state !== 'cancelled' && Boolean(data.bill_of_lading_available) && Boolean(data.bill_of_lading_pallets);
    if (billOffered) html += `<button type="button" data-fl-write-ui class="btn-secondary so-bill-btn" aria-expanded="false"${shortWaiting ? ` disabled aria-describedby="so-slip-locked-${escAttr(data.order_id)}"` : ''} title="${shortWaiting ? escAttr(PACKING_SLIP_LOCKED) : 'Asks for the carrier’s name, then opens the CNS bill of lading to print: two copies, one line per pallet, no lot numbers.'}">Bill of lading</button>`;
    for (const action of (data.state === 'open' ? ['close', 'cancel'] : ['reopen']).filter(orderExitGrant)) html += `<button type="button" class="btn-secondary so-detail-exit-action so-exit-action" data-action="${action}" data-order-id="${escAttr(data.order_id)}">${action[0].toUpperCase() + action.slice(1)}</button>`;
    if (data.state === 'open' && data.fulfillment === 'unshipped' && orderExitGrant('cancel')) html += `<button type="button" class="btn-secondary so-detail-exit-action so-exit-action" data-action="cancel_duplicate" data-order-id="${escAttr(data.order_id)}">Cancel as duplicate</button>`;
    // The carrier's name is typed here, on the page (never in a browser prompt).
    if (billOffered && !shortWaiting) html += `<form class="so-bill-form" data-fl-write-ui hidden novalidate><label class="order-edit-field">Carrier’s name <input type="text" class="order-edit-input so-bill-carrier" maxlength="80" autocomplete="off" required></label><button type="submit" class="btn-secondary so-bill-print">Print bill of lading</button><button type="button" class="btn-secondary so-bill-cancel">Not now</button><span class="so-bill-note">Two copies print: one for CNS, one for the driver. FL keeps a record of the print.</span>${data.ship_to_missing ? `<span class="so-bill-warning" role="alert">${escHtml(SHIP_TO_MISSING)}</span>` : ''}</form>`;
    html += renderPaperState(data);
    html += '</div></div><div class="so-case-facts">';
    html += `<span class="so-ordered-total">${SOList.number(ordered)} lb ordered</span>`;
    const valueTotal = orderTotal(lines);
    if (valueTotal != null) html += `<span class="so-order-value">Order total ${orderMoney(valueTotal)}</span>`;
    html += editMode && editableHeader ? `<label class="order-edit-field">Ship by <input type="date" class="order-edit-input order-edit-ship-date" value="${escAttr(data.requested_ship_date || '')}"></label>` : `<span class="so-case-ship-date"><span class="so-fact-label">Ship by</span> ${orderDetailShipDate(data)}</span>`;
    if (data.order_date) html += `<span class="so-order-date">Ordered ${escHtml(formatDateShort(data.order_date))}</span>`;
    html += `<span class="so-customer-po">${data.customer_po ? 'Customer PO ' + escHtml(data.customer_po) : 'No PO'}</span>`;
    if (data.external_order_reference) html += `<span class="so-external-reference">External reference ${escHtml(data.external_order_reference)}</span>`;
    html += '</div><div class="so-dimensions">';
    html += `<div class="so-dimension" data-dimension="status"><span class="so-dimension-label">Status</span>${SOList.trigger('detail-status-' + data.order_id, escHtml(SOList.statusWord(data)), 'The status of this order. The pounds shipped come from the shipments recorded in the ledger.', (data.state !== 'open' ? stateContent : '') + SOList.paragraph(`Ledger shows ${SOList.number(shipped)} of ${SOList.number(ordered)} lb shipped; excludes voided shipments and cancelled lines.`), 'so-state-chip')}${shippedFact ? `<span class="so-shipped-fact">${escHtml(shippedFact)}</span>` : ''}</div>`;
    if (data.state !== 'open' || workLeft) html += `<div class="so-dimension" data-dimension="ready"><span class="so-dimension-label">Ready to ship</span><div class="so-detail-ready-control"${readyByPallets ? ` data-ready-source="${escAttr(data.ready_source || '')}"` : ''}>${readyByPallets && !readyOldTick ? '' : `<label class="so-ready-target"><input type="checkbox" class="order-ready-checkbox so-detail-ready-checkbox" data-order-id="${escAttr(data.order_id)}" aria-label="Ready to ship: ${escAttr(data.order_number)}" ${readyExplanation.attrs}${flag.ready ? ' checked' : ''}${data.state !== 'open' || state.orderReadyWrites.has(String(data.order_id)) ? ' disabled' : ''}></label>`}<button type="button" class="so-explain-trigger so-ready-explanation" ${readyExplanation.attrs} aria-label="Ready to ship explanation">${readyWord}</button>${readyByPallets && !readyOldTick && data.state === 'open' ? `<a class="so-ready-pallets-link" href="pallets.html?order=${encodeURIComponent(data.order_id)}">Pallets</a>` : ''}${readyExplanation.content}</div></div>`;
    html += `<div class="so-dimension" data-dimension="health"><span class="so-dimension-label">Health</span>${SOList.trigger('detail-health-' + data.order_id, (level === 'quiet' ? '' : '⚠ ') + healthLabel, 'Health highlights work that needs attention based on stock and the ship-by date.', SOList.healthContent(data) || SOList.paragraph('No attention needed.'), 'so-health so-health-' + level, 'Health details: ' + healthLabel)}</div></div>`;
    if (data.state !== 'open') {
      const changed = [data.state_changed_at ? SOList.stamp(data.state_changed_at) : '', data.state_changed_by ? 'by ' + data.state_changed_by : ''].filter(Boolean).join(' ');
      if (changed || data.related_so_id) html += `<p class="so-state-provenance">${changed ? escHtml((data.state === 'closed' ? 'Closed' : 'Cancelled') + ' ' + changed) : ''}${data.related_so_id ? ` <a class="so-related-order" data-related-so-id="${escAttr(data.related_so_id)}" href="${escAttr(FLDesign.recordURL({ type: 'order', id: data.related_so_id }))}" data-order-id="${escAttr(data.related_so_id)}">Related SO ${escHtml(data.related_so_number || SOList.number(data.related_so_id))}</a>` : ''}</p>`;
    }
    if (!editableHeader) html += `<p class="order-edit-locked">${data.state === 'open' ? 'Header editing is unavailable after pounds have shipped.' : 'Reopen the order before editing its header.'}</p>`;
    html += renderOrderEditActions(data, editMode) + renderShippedCorrection(data, editMode);
    html += `<div class="order-edit-message${successMessage ? ' success' : ''}" role="status" aria-live="polite">${escHtml(successMessage)}</div></header>`;

    const canCancelLines = editMode && orderGrant('cancel_order_line');
    if (lines.length) {
      html += '<div class="order-detail-table-wrap"><table class="orders-table so-detail-lines-table' + (editMode ? ' is-editing' : '') + '"><thead><tr><th>Product</th><th class="num">Ordered</th>';
      if (editMode) html += '<th class="num">Price</th>';
      html += '<th class="num">Amount</th><th class="num">Shipped effective lb</th><th class="num">Remaining lb</th><th class="num">Allocated lb</th><th class="num">Unallocated lb</th><th>Health</th><th>Line status</th></tr></thead><tbody>';
      const columns = editMode ? 10 : 9;
      for (const line of lines) {
        const q = orderLineQuantities(line);
        const unit = q.service ? 'units' : 'lb';
        const suffix = q.service ? ' units' : '';
        const product = line.product || line.product_name || line.name || 'Product not recorded';
        const cancelled = line.line_status === 'cancelled';
        const lineEditable = editMode && data.state === 'open' && !['fulfilled', 'cancelled'].includes(line.line_status);
        const shippedLb = q.service ? 0 : orderLineShipped(line);
        const lineDetails = (data.health?.info_detail || []).filter(item => String(item.line_id) === String(line.line_id));
        const health = lineDetails.length ? SOList.trigger('line-health-' + line.line_id, 'Allocation details', 'Reservation information for this line.', lineDetails.map(item => SOList.paragraph(`${item.product_name || item.sku || product}: ${SOList.number(item.unallocated_lb)} lb not allocated.`)).join(''), 'so-line-health') : '';
        const statusText = { pending: 'Pending', confirmed: 'Confirmed', partial: 'Partial', fulfilled: 'Fulfilled', cancelled: 'Cancelled' }[line.line_status] || 'Pending';
        const status = SOList.trigger('line-state-' + line.line_id, statusText, 'Line status tracks work on this individual order line.', SOList.paragraph(cancelled ? 'This cancelled line stays in the order history and is excluded from physical totals and the order total.' : q.remaining == null ? 'A remaining quantity is not recorded for this line.' : `${product}: ${SOList.number(q.remaining)} ${unit} remains on this line.`), 'so-line-status');
        const palletResult = PalletCalculations.calculateLinePallets(line, line.unit_count);
        const productContent = (line.sku ? SOList.paragraph('SKU: ' + line.sku) : '') + (q.service ? SOList.paragraph('This service or non-weight line uses units and is excluded from physical-weight totals.') : SOList.paragraph(palletResult.calculatedPallets == null ? 'Pallet estimate unavailable.' : SOList.number(palletResult.calculatedPallets, 'pallets') + ' pallets ordered.'));
        const caseSize = orderLineCaseSize(line);
        const basis = orderLinePriceBasis(line);
        const cancellable = lineEditable && canCancelLines && !shippedLb;
        const amount = line.amount ?? line.line_value;
        html += `<tr class="${lineEditable ? 'order-line-edit-row ' : ''}${cancelled ? 'so-line-cancelled' : ''}" data-line-id="${escAttr(line.line_id)}"${lineEditable && caseSize ? ` data-case-size-lb="${escAttr(caseSize)}"` : ''}>`;
        let productCell = `<div class="order-product-cell">${SOList.trigger('line-product-' + line.line_id, escHtml(product), 'The product or service ordered on this line.', productContent, 'so-line-product')}${q.service ? '' : `<button type="button" class="btn-sm order-inventory-toggle" data-line-id="${escAttr(line.line_id)}" aria-expanded="false" aria-controls="order-inventory-${escAttr(line.line_id)}">Inventory</button>`}</div>`;
        if (cancelled) productCell += `<p class="order-line-cancelled-note">${escHtml(orderLineCancelledText(line))}</p>`;
        if (line.dropped_rest) productCell += `<p class="order-line-cancelled-note order-line-dropped-note">${escHtml(orderLineDroppedText(line))}</p>`;
        if (cancellable) productCell += `<button type="button" class="btn-sm order-line-cancel-btn" data-line-id="${escAttr(line.line_id)}">Cancel line</button>`;
        else if (lineEditable && shippedLb) productCell += `<p class="order-edit-hint order-line-shipped-hint">${SOList.number(shippedLb)} lb already shipped: only the rest can change. The price stays; to stop the rest, lower the quantity to what shipped and type why (on a line sold by the case: the whole cases that cover it).</p>`;
        html += `<td data-label="Product">${productCell}</td>`;
        if (lineEditable) {
          const min = shippedLb ? shippedLb : 0.0001;
          html += line.unit === 'each'
            ? `<td class="num" data-label="Ordered units">${SOList.number(line.quantity)} units</td>`
            : `<td class="num order-edit-num-cell" data-label="Ordered"><div class="order-edit-quantity">${caseSize ? `<label class="order-edit-unit"><input type="number" class="order-edit-input order-line-cases-input" aria-label="Ordered cases: ${escAttr(product)}" min="${escAttr(shippedLb ? Math.ceil(shippedLb / caseSize * 100) / 100 : 0)}" step="1" value="${escAttr(line.quantity_lb == null ? '' : Math.round(Number(line.quantity_lb) / caseSize * 100) / 100)}"><span>cases</span></label>` : ''}<label class="order-edit-unit"><input type="number" class="order-edit-input order-line-qty-input" aria-label="Ordered ${unit}: ${escAttr(product)}" min="${escAttr(min)}" step="0.0001" value="${escAttr(line.quantity_lb ?? '')}"><span>lb</span></label></div>${caseSize ? `<span class="order-edit-hint">${SOList.number(caseSize, Number.isInteger(caseSize) ? 'number' : 'pallets')} lb per case</span>` : ''}</td>`;
          html += `<td class="num order-edit-num-cell" data-label="Price ${basis}"><label class="order-edit-unit"><input type="number" class="order-edit-input order-line-price-input" aria-label="Price ${basis}: ${escAttr(product)}" min="0" step="0.01" value="${escAttr(line.case_price ?? '')}"${shippedLb ? ' disabled title="Part of this line has shipped at this price"' : ''}><span>${basis}</span></label></td>`;
        } else {
          html += `<td class="num" data-label="Ordered">${SOList.number(q.ordered)}${q.service ? suffix : ' lb'}${caseSize ? ` <span class="order-cases">· ${orderCasesText(q.ordered, caseSize)}</span>` : ''}</td>`;
          if (editMode) html += `<td class="num" data-label="Price">${line.case_price == null ? '' : SOList.number(line.case_price, 'money') + ' ' + basis}</td>`;
        }
        html += `<td class="num order-line-amount" data-label="Amount">${orderMoney(amount)}</td>`;
        html += `<td class="num" data-label="Shipped effective ${unit}">${q.shipped == null ? 'Not tracked' : SOList.number(q.shipped) + suffix}</td><td class="num" data-label="Remaining ${unit}">${q.remaining == null ? 'Not tracked' : SOList.number(q.remaining) + suffix}</td>`;
        html += `<td class="num" data-label="Allocated lb">${q.service ? '' : SOList.number(q.allocated)}</td><td class="num" data-label="Unallocated lb">${q.service ? '' : SOList.number(q.unallocated)}</td><td data-label="Health">${health}</td><td data-label="Line status">${status}</td></tr>`;
        if (cancellable) html += `<tr class="order-line-cancel-row hidden" data-line-id="${escAttr(line.line_id)}"><td colspan="${columns}"><label class="order-edit-field order-line-cancel-field">Why is this line cancelled? (required) <input type="text" class="order-edit-input order-line-cancel-reason" maxlength="500" aria-label="Why is ${escAttr(product)} cancelled? (required)"></label> <button type="button" class="btn-sm order-line-keep-btn" data-line-id="${escAttr(line.line_id)}">Keep line</button></td></tr>`;
        if (lineEditable && !q.service) html += `<tr class="order-line-drop-row hidden" data-line-id="${escAttr(line.line_id)}"><td colspan="${columns}"><label class="order-edit-field order-line-cancel-field">This is what already shipped, so the rest is dropped. Why? (required) <input type="text" class="order-edit-input order-line-drop-reason" maxlength="500" aria-label="Why will the rest of ${escAttr(product)} not ship? (required)"></label></td></tr>`;
        html += `<tr id="order-inventory-${escAttr(line.line_id)}" class="order-inventory-row hidden"><td colspan="${columns}"></td></tr>`;
      }
      html += '</tbody></table></div>';
    } else html += '<p class="so-detail-empty">No line items on this order.</p>';
    if (editMode && orderGrant('add_order_lines') && canAddOrderLines(data)) {
      html += '<section class="order-add-lines"><h3>Add product</h3><div class="order-new-lines"></div><button type="button" class="btn-secondary order-add-line-btn">Add product</button></section>';
    }
    if (editMode) html += `<p class="order-edit-total">Order total after these changes: <strong data-edit-total>${orderMoney(orderTotal(lines)) || 'no prices'}</strong></p>`;
    html += renderAllocationSection(data) + renderShippingPreviewSection(data) + renderPapersPrinted(data);
    if (editMode && editableHeader) html += `<section class="order-notes-card order-notes-edit"><h3>Notes</h3><textarea class="order-edit-input order-edit-notes" aria-label="Order notes" rows="4">${escHtml(data.notes || '')}</textarea></section>`;
    else if (data.notes?.trim()) html += `<section class="order-notes-card"><h3>Notes</h3><p>${escHtml(data.notes)}</p></section>`;
    container.innerHTML = html + '</article>';
    SOList.bindExplanations(container);
    bindOrderInventoryToggles(container, lines);
    bindOrderDetailEditControls(container);
    bindOrderDetailActions(container, data);
    bindAllocationControls(container);
  }

  function closeOrderDetail() {
    const editor = document.getElementById('order-detail-container');
    if (globalThis.FLLayout?.work?.mayLeave(editor) === false) return;
    globalThis.FLLayout?.work?.saved(editor);
    SOList.closeExplanation();
    FLDesign.setRecord(null);
    const listView = document.getElementById('orders-list-view');
    const detailView = document.getElementById('order-detail-view');

    detailView.classList.add('hidden');
    listView.style.display = '';
    clearInterval(state.allocationCountdownTimer);
    state.allocationCountdownTimer = null;

    // Restore scroll position
    window.scrollTo(0, state.ordersScrollTop);
    refreshOrders();
  }

  function initOrders() {
    if (globalThis.FLLayout) FLLayout.showOverdue = () => {
      // Returning to an unfinished order takes priority over the list shortcut.
      const detail = document.getElementById('order-detail-view');
      if (FLLayout.work.dirty(document.getElementById('orders-list-view'))) return;
      if (!detail.classList.contains('hidden')) {
        if (FLLayout.work.dirty(detail)) return;
        closeOrderDetail();
      }
      clearOrdersFilters();
      selectOrdersTab('overdue');
    };
    state.ordersTab = 'open';
    let searchTimer;
    document.querySelectorAll('[data-orders-tab]').forEach(button => {
      button.addEventListener('click', () => { clearTimeout(searchTimer); ordersTabClicked(button.dataset.ordersTab); });
      button.addEventListener('keydown', event => {
        const tabs = [...document.querySelectorAll('[data-orders-tab]:not([hidden])')];
        const index = tabs.indexOf(button);
        let next;
        if (event.key === 'ArrowRight') next = tabs[(index + 1) % tabs.length];
        if (event.key === 'ArrowLeft') next = tabs[(index + tabs.length - 1) % tabs.length];
        if (event.key === 'Home') next = tabs[0];
        if (event.key === 'End') next = tabs.at(-1);
        if (next) { event.preventDefault(); next.focus(); next.click(); next.scrollIntoView({ block: 'nearest', inline: 'nearest' }); }
      });
    });
    document.getElementById('orders-customer-search').addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(ordersSearchChanged, 250);
    });
    document.getElementById('orders-product-filter').addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(ordersSearchChanged, 250);
    });
    for (const id of ['orders-date-from', 'orders-date-to']) document.getElementById(id).addEventListener('change', ordersSearchChanged);
    document.getElementById('orders-clear-filters').addEventListener('click', () => {
      const filtered = Object.values(ordersFilters()).some(Boolean);
      clearOrdersFilters();
      // With nothing typed, the only thing left to clear is the dispatch list itself.
      selectOrdersTab(state.ordersTab === 'dispatch_review' && !filtered ? 'open' : state.ordersTab);
      document.getElementById('orders-customer-search').focus();
    });
    document.getElementById('orders-dispatch-clear').addEventListener('click', () => {
      clearOrdersFilters();
      selectOrdersTab('open');
      document.getElementById('so-tab-open').focus();
    });
    document.getElementById('orders-export-btn').addEventListener('click', exportOrdersCsv);
    document.getElementById('orders-matrix-export-btn').addEventListener('click', exportOrdersMatrix);
    document.getElementById('order-back-btn').addEventListener('click', closeOrderDetail);
  }

  // ── Expected Receipts (FR-2) ──
  // Minimal view over GET /expected-receipts. `remaining` and `is_overdue`
  // come from the API (ledger SUM, floored at 0) — nothing is computed here.

  state.erData = [];
  state.erLoaded = false;
  state.erEditing = null;        // record being edited, or null for create
  state.erSuppliers = [];
  state.erProductTimer = null;
  state.erIntake = null;         // AI intake session: {documentId, extraction, match, lines, force}

  async function refreshExpectedReceipts({ headers } = {}) {
    hideError('er-error');
    const latest = beginLoad('er-error');
    const container = document.getElementById('er-table-container');
    const status = document.getElementById('er-status-filter').value;
    if (!state.erLoaded || status !== state.erScope) container.innerHTML = '<div class="loading-indicator">Loading purchase orders...</div>';
    try {
      const params = new URLSearchParams({ status, limit: '500' });
      const data = await fetchSalesAPI('/expected-receipts?' + params.toString(), { headers });
      if (!latest()) return;
      state.erData = data.expected_receipts || [];
      state.erScope = status;
      state.erLoaded = true;
      markRefreshed('er-error', status === 'open' || status === 'all');
      renderExpectedReceipts();
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      showLoadError('er-error', 'Failed to load purchase orders', e, refreshExpectedReceipts);
    }
  }

  function getFilteredExpectedReceipts() {
    const q = document.getElementById('er-text-filter').value.trim().toLowerCase();
    const overdueOnly = document.getElementById('er-overdue-only').checked;
    return state.erData.filter(r => {
      if (overdueOnly && !r.is_overdue) return false;
      if (!q) return true;
      const hay = [r.product_name, r.odoo_code, r.supplier_name, r.reference_number, r.notes]
        .filter(Boolean).join(' ').toLowerCase();
      return hay.includes(q);
    });
  }

  function erStatusBadge(r) {
    if (r.status === 'open') {
      return r.is_overdue
        ? `<span class="so-badge er-badge er-badge-overdue" title="${escAttr(r.days_overdue + ' day(s) past expected date')}">Overdue ${r.days_overdue}d</span>`
        : '<span class="so-badge er-badge er-badge-open">Open</span>';
    }
    if (r.status === 'closed') return '<span class="so-badge er-badge er-badge-closed">Closed</span>';
    return '<span class="so-badge er-badge er-badge-cancelled">Cancelled</span>';
  }

  function renderExpectedReceipts() {
    const container = document.getElementById('er-table-container');
    const rows = getFilteredExpectedReceipts();
    const openCount = state.erData.filter(r => r.status === 'open').length;
    const overdueCount = state.erData.filter(r => r.is_overdue).length;
    document.getElementById('er-summary').textContent =
      state.erLoaded ? `${rows.length} shown · ${openCount} open · ${overdueCount} overdue` : '';
    renderAttentionStrip();

    if (rows.length === 0) {
      container.innerHTML = `<div class="orders-empty">
        <div class="orders-empty-icon">&#128666;</div>
        No purchase orders match your filters.
      </div>`;
      return;
    }

    let html = '<div class="table-scroll"><table class="orders-table er-table"><thead><tr>';
    html += '<th>Product</th><th>Supplier</th><th class="num">Expected (lb)</th><th class="num">Received (lb)</th><th class="num">Remaining (lb)</th><th>Expected Date</th><th>Reference</th><th>Status</th><th class="er-actions-col"></th>';
    html += '</tr></thead><tbody>';
    for (const r of rows) {
      const cls = ['er-row', r.is_overdue ? 'er-overdue' : '', r.status !== 'open' ? 'er-inactive' : ''].join(' ');
      html += `<tr class="${cls}" data-er-id="${r.id}">`;
      const docLink = r.source_document_id
        ? ` <button type="button" class="er-doc-link" data-doc-id="${r.source_document_id}" title="View the vendor document this receipt came from">&#128206;</button>`
        : '';
      html += `<td><div class="er-product">${escHtml(r.product_name)}${docLink}</div>${r.odoo_code ? `<div class="er-sku">SKU ${escHtml(r.odoo_code)}</div>` : ''}${r.notes ? `<div class="er-notes" title="${escAttr(r.notes)}">${escHtml(r.notes)}</div>` : ''}</td>`;
      html += `<td>${escHtml(r.supplier_name)}</td>`;
      html += `<td class="num">${fmtWt(r.expected_qty)}</td>`;
      html += `<td class="num">${fmtWt(r.received_qty)}${r.over_receipt_qty > 0 ? ` <span class="er-over" title="Over-receipt">(+${fmtWt(r.over_receipt_qty)})</span>` : ''}</td>`;
      html += `<td class="num er-remaining">${fmtWt(r.remaining)}</td>`;
      html += `<td class="${r.is_overdue ? 'date-overdue' : ''}">${formatShipByDate(r.expected_date, Boolean(r.is_overdue))}</td>`;
      html += `<td><span class="er-reference">${escHtml(r.reference_number || '—')}</span></td>`;
      html += `<td>${erStatusBadge(r)}</td>`;
      if (r.status === 'open') {
        html += `<td class="er-actions">
          <button type="button" class="btn-sm er-edit-btn" data-er-id="${r.id}" title="Edit qty / date / reference / notes">Edit</button>
          <button type="button" class="btn-sm er-close-btn" data-er-id="${r.id}" title="Mark as closed (nothing more expected)">Close</button>
          <button type="button" class="btn-sm er-cancel-btn" data-er-id="${r.id}" title="Cancel this purchase order">Cancel</button>
        </td>`;
      } else {
        html += '<td class="er-actions"></td>';
      }
      html += '</tr>';
    }
    html += '</tbody></table></div>';
    container.innerHTML = html;

    container.querySelectorAll('.er-edit-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const rec = state.erData.find(r => r.id === Number(btn.dataset.erId));
        if (rec) openErModal(rec);
      });
    });
    container.querySelectorAll('.er-close-btn').forEach(btn => {
      btn.addEventListener('click', () => erSetStatus(Number(btn.dataset.erId), 'closed', btn));
    });
    container.querySelectorAll('.er-cancel-btn').forEach(btn => {
      btn.addEventListener('click', () => erSetStatus(Number(btn.dataset.erId), 'cancelled', btn));
    });
    container.querySelectorAll('.er-doc-link').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try {
          const data = await fetchSalesAPI(`/purchase-documents/${btn.dataset.docId}/url`);
          window.open(data.url, '_blank', 'noopener');
        } catch (e) {
          showError('er-error', `Could not open the source document: ${e.message}`);
        } finally {
          btn.disabled = false;
        }
      });
    });
  }

  async function erSetStatus(id, status, btn) {
    await FLDashboard.ready;
    if(FLDashboard.writesEnabled)return location.assign(FLReceipts.page('office.html',{action:status==='cancelled'?'cancel_expected_receipt':'update_expected_receipt',expected:id}));
    const rec = state.erData.find(r => r.id === id);
    const label = rec ? `${fmtWt(rec.expected_qty)} lb ${rec.product_name} from ${rec.supplier_name}` : `#${id}`;
    const verb = status === 'closed' ? 'Close' : 'Cancel';
    // Inline two-step confirm (no window.confirm — keeps the page automation-safe).
    if (btn && btn.dataset.armed !== '1') {
      btn.dataset.armed = '1';
      btn.dataset.originalText = btn.textContent;
      btn.textContent = `${verb}? Confirm`;
      btn.classList.add('er-armed');
      setTimeout(() => {
        if (btn.isConnected) {
          btn.dataset.armed = '';
          btn.textContent = btn.dataset.originalText;
          btn.classList.remove('er-armed');
        }
      }, 4000);
      return;
    }
    hideError('er-error');
    if (btn && btn.disabled) return;
    const prevEr = beginSubmit(btn, status === 'closed' ? 'Closing\u2026' : 'Cancelling\u2026');
    try {
      await fetchSalesAPI(`/expected-receipts/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status }),
      });
      await refreshExpectedReceipts();
    } catch (e) {
      showError('er-error', `Failed to ${verb.toLowerCase()} ${label}: ${e.message}`);
    } finally {
      // refreshExpectedReceipts() re-renders the row, so restore only if this
      // button survived; otherwise the replacement starts clean.
      if (btn && btn.isConnected) {
        btn.dataset.armed = '';
        btn.classList.remove('er-armed');
        endSubmit(btn, prevEr && { text: btn.dataset.originalText || prevEr.text, disabled: false });
      }
    }
  }

  async function loadErSuppliers() {
    try {
      const data = await fetchSalesAPI('/suppliers');
      state.erSuppliers = data.suppliers || [];
      hideError('er-modal-error');
    } catch (e) {
      state.erSuppliers = [];
      if(e.accessUnavailable){
        document.getElementById('er-supplier').replaceChildren();document.getElementById('er-supplier-count').textContent='';
        const el=document.getElementById('er-modal-error');el.classList.remove('hidden');FLDashboard.renderAccess(el,loadErSuppliers);return;
      }
    }
    document.getElementById('er-supplier-filter').value = '';
    document.getElementById('er-supplier-count').textContent = state.erSuppliers.length + ' suppliers shown. Select the exact name and ID.';
    const sel = document.getElementById('er-supplier');
    sel.innerHTML = '<option value="">— select supplier —</option>' +
      state.erSuppliers.map(s => `<option value="${escAttr(s.name)}">${escHtml(s.name)} — #${s.id}</option>`).join('');
  }

  function setErProduct(id, name, sku) {
    document.getElementById('er-product-id').value = id || '';
    const chosen = document.getElementById('er-product-chosen');
    chosen.innerHTML = id ? `Selected: <strong>${escHtml(name)}</strong>${sku ? ` <span class="er-sku">SKU ${escHtml(sku)}</span>` : ''}` : '';
    document.getElementById('er-product-results').classList.add('hidden');
    updateErSaveState();
  }

  async function searchErProducts(q) {
    const box = document.getElementById('er-product-results');
    if (!q) { box.classList.add('hidden'); return; }
    try {
      const data = await fetchSalesAPI('/products/search?q=' + encodeURIComponent(q));
      const products = (data.products || []).slice(0, 12);
      if (!products.length) {
        box.innerHTML = '<div class="er-product-option er-product-none">No products found</div>';
      } else {
        box.innerHTML = products.map(p =>
          `<div class="er-product-option" data-id="${p.id}" data-name="${escAttr(p.name)}" data-sku="${escAttr(p.odoo_code || '')}">${escHtml(p.name)}${p.odoo_code ? ` <span class="er-sku">${escHtml(p.odoo_code)}</span>` : ''}</div>`
        ).join('');
        box.querySelectorAll('.er-product-option[data-id]').forEach(opt => {
          opt.addEventListener('click', () => {
            setErProduct(opt.dataset.id, opt.dataset.name, opt.dataset.sku);
            document.getElementById('er-product-search').value = opt.dataset.name;
          });
        });
      }
      box.classList.remove('hidden');
    } catch (e) {
      box.innerHTML = `<div class="er-product-option er-product-none">Search failed: ${escHtml(e.message)}</div>`;
      box.classList.remove('hidden');
    }
  }

  async function openErModal(record) {
    await FLDashboard.ready;
    if(record?.purchase_id)return location.assign(FLReceipts.page('purchase-orders.html',{order:record.purchase_id}));
    if(FLDashboard.writesEnabled)return location.assign(FLReceipts.page('office.html',{action:record?'update_expected_receipt':'create_expected_receipt',...(record?{expected:record.id}:{})}));
    state.erEditing = record || null;
    hideError('er-modal-error');
    document.getElementById('er-save-btn').textContent = record ? 'Save purchase order changes' : 'Create purchase order';
    document.getElementById('er-modal-title').textContent = record ? `Edit purchase order #${record.id}` : 'New purchase order';
    erResetIntake();
    // Dropzone only on create — edit mode changes one existing record.
    document.getElementById('er-dropzone').classList.toggle('hidden', !!record);
    await loadErSuppliers();
    const productGroup = document.getElementById('er-product-group');
    const supplierSel = document.getElementById('er-supplier');
    if (record) {
      // Product & supplier are fixed once created (auto-match key); edit the rest.
      productGroup.classList.add('hidden');
      supplierSel.value = record.supplier_name;
      supplierSel.disabled = true;
      document.getElementById('er-qty').value = record.expected_qty;
      document.getElementById('er-date').value = record.expected_date || '';
      document.getElementById('er-reference').value = record.reference_number || '';
      document.getElementById('er-notes').value = record.notes || '';
    } else {
      productGroup.classList.remove('hidden');
      document.getElementById('er-product-search').value = '';
      setErProduct(null);
      supplierSel.disabled = false;
      supplierSel.value = '';
      document.getElementById('er-qty').value = '';
      document.getElementById('er-date').value = '';
      document.getElementById('er-reference').value = '';
      document.getElementById('er-notes').value = '';
    }
    updateErSaveState();
    document.getElementById('er-modal-overlay').classList.remove('hidden');
    (record ? document.getElementById('er-qty') : document.getElementById('er-product-search')).focus();
  }

  function closeErModal() {
    globalThis.FLLayout?.work?.saved(document.getElementById('er-modal-overlay'));
    document.getElementById('er-modal-overlay').classList.add('hidden');
    state.erEditing = null;
    erResetIntake();
  }

  function updateErSaveState() {
    const missing = [];
    if (!state.erEditing && !document.getElementById('er-product-id').value) missing.push('select a product');
    if (!state.erEditing && !document.getElementById('er-supplier').value) missing.push('select a supplier');
    const qty = readNumericInput(document.getElementById('er-qty'));
    if (!qty.valid || !(qty.value > 0)) missing.push('enter a quantity greater than zero in pounds');
    document.getElementById('er-save-help').textContent = missing.length
      ? 'To save: ' + missing.join('; ') + '.' : 'Ready to save.';
    document.getElementById('er-save-btn').disabled = !!state.erSaving || missing.length > 0;
    return missing.length === 0;
  }

  async function saveEr() {
    await FLDashboard.ready;
    if(FLDashboard.writesEnabled)return location.assign(FLReceipts.page('office.html',{action:state.erEditing?'update_expected_receipt':'create_expected_receipt',...(state.erEditing?{expected:state.erEditing.id}:{})}));
    if (state.erSaving || !updateErSaveState()) return;
    hideError('er-modal-error');
    const qtyField = document.getElementById('er-qty');
    const qtyRead = readNumericInput(qtyField);
    if (!qtyRead.valid) {
      showError('er-modal-error', qtyRead.empty
        ? 'Enter the expected qty in pounds.'
        : 'Expected qty must be a number \u2014 "' + qtyField.value + '" is not. Enter digits only, e.g. 2000.');
      qtyField.focus();
      return;
    }
    const qty = qtyRead.value;
    if (!(qty > 0)) { showError('er-modal-error', 'Expected qty must be a positive number of pounds.'); qtyField.focus(); return; }
    const expectedDate = document.getElementById('er-date').value || null;
    const reference = document.getElementById('er-reference').value.trim() || null;
    const notes = document.getElementById('er-notes').value.trim() || null;
    const btn = document.getElementById('er-save-btn');
    state.erSaving = true;
    btn.disabled = true;
    try {
      if (state.erEditing) {
        await fetchSalesAPI(`/expected-receipts/${state.erEditing.id}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ expected_qty: qty, expected_date: expectedDate, reference_number: reference, notes }),
        });
      } else {
        const productId = document.getElementById('er-product-id').value;
        const supplierName = document.getElementById('er-supplier').value;
        if (!productId) { showError('er-modal-error', 'Pick a product from the search results.'); return; }
        if (!supplierName) { showError('er-modal-error', 'Pick a supplier.'); return; }
        await fetchSalesAPI('/expected-receipts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            product_id: Number(productId), supplier_name: supplierName, expected_qty: qty,
            expected_date: expectedDate, reference_number: reference, notes,
          }),
        });
      }
      closeErModal();
      await refreshExpectedReceipts();
    } catch (e) {
      // Surface the API's structured message (e.g. supplier candidates) when present.
      let msg = e.message;
      const m = /HTTP \d+: (.*)$/s.exec(e.message);
      if (m) {
        try {
          const body = JSON.parse(m[1]);
          const d = body.detail || {};
          msg = (d.message || (body.error_detail && body.error_detail.message) || e.message);
          if (Array.isArray(d.suggestions) && d.suggestions.length) msg += ' Candidates: ' + d.suggestions.join(', ');
        } catch (_) { /* leave raw */ }
      }
      showError('er-modal-error', msg);
    } finally {
      state.erSaving = false;
      updateErSaveState();
    }
  }

  // ── AI intake: dropzone → extract → match → review → approve ──
  // (migration 049; docs/designs/expected-receipt-intake.md). The model only
  // reads the document; every value below is reviewed by a human and created
  // through the same endpoint family as manual entry.

  const ER_INTAKE_MIMES = ['image/png', 'image/jpeg', 'application/pdf'];
  const ER_INTAKE_MAX_BYTES = 15 * 1024 * 1024;

  function erResetIntake() {
    state.erIntake = null;
    const status = document.getElementById('er-extract-status');
    status.classList.add('hidden');
    status.innerHTML = '';
    document.getElementById('er-file-input').value = '';
    document.getElementById('er-review-body').classList.add('hidden');
    document.getElementById('er-review-body').innerHTML = '';
    document.getElementById('er-manual-body').classList.remove('hidden');
    document.getElementById('er-dropzone').classList.remove('hidden', 'er-dragover');
    document.querySelector('.er-modal').classList.remove('er-reviewing');
  }

  function erExtractStatus(html) {
    const el = document.getElementById('er-extract-status');
    el.innerHTML = html;
    el.classList.remove('hidden');
  }

  async function erHandleFile(file) {
    if (!file) return;
    let mime = (file.type || '').toLowerCase();
    if (mime === 'image/jpg') mime = 'image/jpeg';
    if (!ER_INTAKE_MIMES.includes(mime)) {
      erExtractStatus(`<span class="error-msg">"${escHtml(file.name)}" is not a PNG, JPG, or PDF.</span>`);
      return;
    }
    if (file.size > ER_INTAKE_MAX_BYTES) {
      erExtractStatus(`<span class="error-msg">"${escHtml(file.name)}" is over the 15 MB limit.</span>`);
      return;
    }
    // Audit fix 8: upload and extraction are separate requests. The upload is
    // quick and returns the document_id immediately, so a slow vision call can
    // never lose it; extraction then gets its own 90-second budget.
    erExtractStatus(`Uploading <strong>${escHtml(file.name)}</strong>… (nothing is created yet)`);
    const form = new FormData();
    form.append('file', file, file.name);
    let uploaded;
    try {
      // No Content-Type header — the browser sets the multipart boundary.
      uploaded = await fetchSalesAPI('/expected-receipts/extract', { method: 'POST', body: form, timeoutMs: ER_UPLOAD_TIMEOUT_MS });
    } catch (e) {
      // Audit-2 fix 8: the server dedupes on the file's sha256, so re-dropping
      // the same file after a timeout resumes the existing document row
      // (200 + the original document_id) instead of minting a sibling.
      if (FL.isStall(e)) {
        erExtractStatus('<span class="error-msg">Upload timed out. Drop the same file again to resume.</span>');
        return;
      }
      const d = (apiErrorDetail(e) || {}).detail || apiErrorDetail(e) || {};
      erExtractStatus(`<span class="error-msg">Upload failed: ${escHtml((d.message || e.message || '').slice(0, 300))}</span>`);
      return;
    }
    await erRunExtraction(uploaded.document_id, uploaded.already_seen);
  }

  const ER_UPLOAD_TIMEOUT_MS = 60000;   // a 15 MB photo on a slow uplink
  const ER_EXTRACT_TIMEOUT_MS = 90000;  // audit fix 8: vision-model budget

  async function erRunExtraction(documentId, alreadySeen) {
    erExtractStatus(`Reading document #${documentId} with the extraction model… (can take up to ~90 seconds; nothing is created yet)`);
    try {
      const data = await fetchSalesAPI(`/purchase-documents/${documentId}/extract`, { method: 'POST', timeoutMs: ER_EXTRACT_TIMEOUT_MS });
      if (alreadySeen) data.already_seen = true;
      await erStartReview(data);
    } catch (e) {
      const d = (apiErrorDetail(e) || {}).detail || apiErrorDetail(e) || {};
      erExtractStatus(
        `<span class="error-msg">${escHtml((d.message || e.message || 'Extraction failed.').slice(0, 300))}</span>` +
        `<button type="button" class="btn-sm er-retry-btn" data-doc-id="${documentId}">Retry extraction</button>`);
      document.querySelector('#er-extract-status .er-retry-btn').addEventListener('click', () => erRunExtraction(documentId, alreadySeen));
    }
  }

  async function erStartReview(extractResponse) {
    globalThis.FLLayout?.work?.mark(document.getElementById('er-modal-overlay'));
    state.erIntake = {
      documentId: extractResponse.document_id,
      storagePath: extractResponse.storage_path,
      alreadySeen: !!extractResponse.already_seen,
      extraction: extractResponse.extraction,
      match: null,
      lines: [],
      // Audit fix 4: header edits live in state (not just DOM inputs) so
      // rerenders can never restore the extracted values over a correction.
      supplierId: null,
      reference: extractResponse.extraction.reference_number || '',
      expectedDate: extractResponse.extraction.expected_delivery_date || '',
      // Audit fix 4: the duplicate override is armed for one exact
      // (supplier, reference) pair; editing either disarms it.
      forceKey: null,
      // Audit fix 4: stale /match responses are discarded by sequence number,
      // and Approve is disabled while a match request is in flight.
      matchSeq: 0,
      matching: false,
      // Audit-2 fix 4a: true after a FAILED re-match — the lines were reset
      // to unconfirmed and Approve stays disabled until a match succeeds.
      matchStale: false,
    };
    erExtractStatus(`Extracted ${extractResponse.extraction.lines.length} line(s). Matching against the ledger…`);
    await erRunMatch();
  }

  async function erRunMatch() {
    const intake = state.erIntake;
    if (!intake) return;
    const seq = ++intake.matchSeq;
    intake.matching = true;
    // Audit-2 fix 4b: the in-flight lines are about to be replaced — lock
    // them (mutators refuse edits) and render every line input disabled.
    ERIntake.lockLines(intake.lines);
    if (intake.lines.length) renderErReview();
    try {
      // The match request reflects the CURRENT review state (edited reference,
      // edited qty/unit) so conversions and the duplicate warning stay honest.
      const reqLines = intake.lines.length
        ? intake.lines.map(l => ({ vendor_description: l.vendor_description, quantity: l.quantity, unit: l.unit }))
        : intake.extraction.lines;
      const match = await fetchSalesAPI('/expected-receipts/match', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ extraction: {
          ...intake.extraction,
          reference_number: (intake.reference || '').trim() || null,
          lines: reqLines,
        } }),
      });
      if (state.erIntake !== intake || seq !== intake.matchSeq) return; // stale response — discard
      intake.match = match;
      intake.supplierId = match.supplier.match ? match.supplier.match.supplier_id : null;
      // Audit fixes 1+4: fuzzy stays a suggestion; a re-match preserves
      // exclusions and agreeing product picks instead of resetting the review.
      intake.lines = ERIntake.mergeRematch(intake.lines, match.lines);
      intake.matching = false;
      intake.matchStale = false;
      renderErReview();
    } catch (e) {
      if (state.erIntake !== intake || seq !== intake.matchSeq) return;
      intake.matching = false;
      // Audit-2 fix 4a: the review on screen was matched against the OLD
      // supplier/reference. Keep the user's selection, but reset every line
      // to unconfirmed and hold Approve until a re-match succeeds — even
      // re-picking products by hand must not approve against stale
      // match/duplicate data.
      intake.matchStale = true;
      intake.lines = ERIntake.applyRematchFailure(intake.lines);
      if (intake.lines.length) {
        renderErReview();
        showError('er-review-error',
          `Matching failed: ${(e.message || '').slice(0, 300)} — line matches were reset; fix the connection and re-select the supplier (or press Retry matching) before approving.`);
      } else {
        erExtractStatus(`<span class="error-msg">Matching failed: ${escHtml(e.message.slice(0, 300))}</span>`);
      }
    }
  }

  function erLbSourceLabel(src) {
    return {
      alias: 'saved alias', unit_is_lb: 'unit is lb', parsed_description: 'from description',
      case_size: 'product case wt', kg: 'kg→lb', manual: 'manual', computed: 'qty × lb/unit',
      document: 'from document', edited: 'edited', none: '',
    }[src] || src || '';
  }

  // A human pick renders as 'Chosen' — the Fuzzy badge never coexists with an
  // enabled Approve (the pick sets match_source='chosen' in intake-logic.js).
  function erMatchBadge(line) {
    const cls = { alias: 'er-match-alias', exact: 'er-match-exact', chosen: 'er-match-chosen', fuzzy: 'er-match-fuzzy', none: 'er-match-none' }[line.match_source] || 'er-match-none';
    const label = line.match_source === 'alias' ? 'Alias'
      : line.match_source === 'exact' ? 'Exact'
      : line.match_source === 'chosen' ? 'Chosen'
      : line.match_source === 'fuzzy' ? `Fuzzy ${Math.round(line.confidence * 100)}%`
      : 'No match';
    return `<span class="er-match-badge ${cls}">${label}</span>`;
  }

  function renderErReview() {
    const intake = state.erIntake;
    const body = document.getElementById('er-review-body');
    document.getElementById('er-manual-body').classList.add('hidden');
    document.getElementById('er-dropzone').classList.add('hidden');
    document.querySelector('.er-modal').classList.add('er-reviewing');
    document.getElementById('er-modal-title').textContent = 'Review Extracted Receipt';
    document.getElementById('er-extract-status').classList.add('hidden');

    const ex = intake.extraction;
    // Audit-2 fix 4b: while a match request is in flight every input and
    // picker is disabled — not just Approve. The state-level guards in
    // intake-logic.js enforce the same rule for anything that slips by.
    const dis = intake.matching ? 'disabled' : '';
    const supMatch = intake.match.supplier;
    // Audit fix 4: the header renders from state — never from the raw
    // extraction — so a rerender can't undo the user's corrections.
    const supplierOptions = ['<option value="">— select supplier —</option>']
      .concat(state.erSuppliers.map(s =>
        `<option value="${s.id}" ${intake.supplierId === s.id ? 'selected' : ''}>${escHtml(s.name)}</option>`))
      .join('');
    const supplierHint = supMatch.match
      ? ''
      : `<div class="er-lb-missing">No supplier matches "${escHtml(ex.supplier_name)}".` +
        (supMatch.candidates.length ? ` Close: ${supMatch.candidates.map(c => escHtml(c.name)).join(', ')}.` : '') +
        `</div><button type="button" class="btn-sm er-supplier-create-btn" id="er-review-create-supplier">Create supplier "${escHtml(ex.supplier_name)}"</button>`;

    const dup = intake.match.duplicate_warning;
    const dupBanner = dup ? `
      <div class="er-dup-banner">&#9888;&#65039; Possible duplicate: this supplier already has
        ${dup.existing.map(x => `#${x.id} (${escHtml(x.status)}, ${fmtWt(x.expected_qty)} lb)`).join(', ')}
        with reference "${escHtml(intake.reference || '')}". Approving will ask you to confirm.
      </div>` : '';

    // One stacked card per line — the modal is ~500px wide and must never
    // scroll horizontally (LAYOUT-003/DATA-001: compact stacked cards, one
    // per record). Card: vendor text + badge / product row / quantity row
    // (qty × unit → lb/unit → expected lb, source tag under each value) /
    // include + save-alias footer.
    let rows = '';
    intake.lines.forEach((l, i) => {
      // Audit fix 1: a fuzzy match is rendered as a pre-highlighted candidate
      // (er-line-suggest-primary), never as a selection — the picker stays
      // open until a human clicks a product.
      const suggestions = (l.suggested && !l.candidates.some(c => c.product_id === l.suggested.product_id)
        ? [l.suggested, ...l.candidates] : l.candidates).slice(0, 3);
      const prodRow = l.chosen
        ? `<div class="er-line-product">
             <div class="er-line-product-name">${escHtml(l.chosen.name)}${l.chosen.odoo_code ? ` <span class="er-sku">${escHtml(l.chosen.odoo_code)}</span>` : ''}</div>
             <button type="button" class="btn-sm er-line-change" data-i="${i}" ${dis}>Change</button>
           </div>`
        : `<div class="er-line-product">
             <div class="er-line-picker"><input type="text" class="er-line-search" data-i="${i}" ${dis}
               placeholder="Search products…" autocomplete="off" aria-label="Product for this line"
               value=""><div class="er-product-results hidden" id="er-line-results-${i}"></div></div>
           </div>` +
          (suggestions.length ? `<div class="er-line-suggestions er-sku">Suggestions: ${suggestions.map(c =>
             `<a href="#" class="er-line-suggest${l.suggested && l.suggested.product_id === c.product_id ? ' er-line-suggest-primary' : ''}" data-i="${i}" data-pid="${c.product_id}" data-name="${escAttr(c.name)}" data-sku="${escAttr(c.odoo_code || '')}">${escHtml(c.name)}</a>`).join(' · ')}</div>` : '');
      // lb inputs NEVER carry a placeholder or default — an empty value stays
      // visibly empty with a "needs lb" flag (INPUT-022: nothing hint-shaped
      // that could be misread as an entered value).
      const needsLb = `<span class="er-lb-missing" title="Set the pounds before approving">needs lb</span>`;
      const srcTag = (src, title) => src && src !== 'none'
        ? `<span class="er-lb-source" title="${title}">${erLbSourceLabel(src)}</span>` : needsLb;
      rows += `<div class="er-line-card${l.include ? '' : ' er-line-excluded'}" data-line="${i}">
        <div class="er-line-top">
          <div class="er-line-vendor-desc">${escHtml(l.vendor_description)}</div>
          ${erMatchBadge(l)}
        </div>
        ${prodRow}
        <div class="er-line-qtyrow">
          <div class="er-qcell er-qcell-qty">
            <label>Qty × unit</label>
            <div class="er-qcell-inputs">
              <input type="number" step="any" min="0" class="er-line-qty" data-i="${i}" value="${l.quantity}" ${dis} aria-label="Quantity">
              <span class="er-qcell-times">×</span>
              <input type="text" class="er-line-unit" data-i="${i}" value="${escAttr(l.unit || '')}" ${dis} aria-label="Unit">
            </div>
            <span class="er-lb-source" title="Where quantity and unit came from">${erLbSourceLabel(l.qty_source || 'document')}</span>
          </div>
          <span class="er-qarrow" aria-hidden="true">→</span>
          <div class="er-qcell">
            <label>lb / unit</label>
            <input type="number" step="any" min="0" class="er-line-lbper" data-i="${i}" value="${l.lb_per_unit != null ? l.lb_per_unit : ''}" ${dis} aria-label="Pounds per unit">
            ${srcTag(l.lb_source, 'Where this conversion came from')}
          </div>
          <span class="er-qarrow" aria-hidden="true">→</span>
          <div class="er-qcell">
            <label>Expected lb</label>
            <input type="number" step="any" min="0" class="er-line-qtylb" data-i="${i}" value="${l.qty_lb != null ? l.qty_lb : ''}" ${dis} aria-label="Expected pounds">
            ${l.qty_lb != null && l.qty_lb_source ? srcTag(l.qty_lb_source, 'Where this value came from') : needsLb}
          </div>
        </div>
        <div class="er-line-foot">
          <label class="er-line-toggle"><input type="checkbox" class="er-line-include" data-i="${i}" ${l.include ? 'checked' : ''} ${dis}> Include</label>
          <label class="er-line-toggle${l.chosen && !intake.matching ? '' : ' er-line-toggle-off'}"
            title="Remember this supplier wording → product (and the conversion, when it matches the expected lb)">
            <input type="checkbox" class="er-line-savealias" data-i="${i}"
              ${l.save_alias ? 'checked' : ''} ${l.chosen && !intake.matching ? '' : 'disabled'}> Save alias</label>
        </div>
      </div>`;
    });

    const included = intake.lines.filter(l => l.include);
    const ready = included.length > 0 && included.every(ERIntake.lineApprovable);
    const totalLb = included.reduce((s, l) => s + (l.qty_lb > 0 ? l.qty_lb : 0), 0);
    // Audit fix 4: force stays armed only for the exact reviewed pair.
    const forceArmed = intake.forceKey != null
      && intake.forceKey === ERIntake.forceKey(intake.supplierId, intake.reference);

    body.innerHTML = `
      <div class="er-review-doc-meta">
        Document #${intake.documentId}${ex.document_date ? ` · dated ${escHtml(ex.document_date)}` : ''}
        · <a href="#" id="er-review-view-doc">view file</a>
        ${intake.alreadySeen ? ' · <strong>this exact file was uploaded before</strong>' : ''}
      </div>
      ${dupBanner}
      <div class="er-review-header">
        <div class="form-group">
          <label for="er-review-supplier">Supplier</label>
          <select id="er-review-supplier" ${dis}>${supplierOptions}</select>
          ${supplierHint}
        </div>
        <div class="form-group">
          <label for="er-review-reference">Reference #</label>
          <input type="text" id="er-review-reference" value="${escAttr(intake.reference || '')}" placeholder="Supplier order / confirmation #" ${dis}>
        </div>
        <div class="form-group">
          <label for="er-review-date">Expected date</label>
          <input type="date" id="er-review-date" value="${escAttr(intake.expectedDate || '')}" ${dis}>
        </div>
      </div>
      <div class="er-line-cards">${rows}</div>
      <div id="er-review-error" class="error-msg hidden"></div>
      <div class="er-review-footer">
        <span class="er-review-totals">${included.length} of ${intake.lines.length} line(s) · ${fmtWt(totalLb)} lb total${intake.matching ? ' · matching…' : ''}${(() => {
          // FEEDBACK-008: while Approve is unavailable, say why right here.
          const blockers = included.filter(l => !ERIntake.lineApprovable(l)).length;
          return blockers && !intake.matching ? ` · <span class="er-review-blockers">${blockers} line(s) need a product or lb</span>` : '';
        })()}</span>
        <span>
          ${intake.matchStale ? '<button type="button" id="er-review-rematch" class="btn-sm">Retry matching</button>' : ''}
          <button type="button" id="er-review-back" class="btn-sm">Start over</button>
          <button type="button" id="er-review-approve" class="btn-refresh er-approve-btn${forceArmed ? ' er-force-armed' : ''}" ${ready && !intake.matching && !intake.matchStale ? '' : 'disabled'}>
            ${forceArmed ? `Create anyway — duplicates exist` : `Approve — create ${included.length} purchase order(s)`}
          </button>
        </span>
      </div>`;
    body.classList.remove('hidden');
    erWireReviewEvents();
  }

  function erWireReviewEvents() {
    const intake = state.erIntake;
    const body = document.getElementById('er-review-body');

    body.querySelector('#er-review-view-doc').addEventListener('click', async (e) => {
      e.preventDefault();
      try {
        const data = await fetchSalesAPI(`/purchase-documents/${intake.documentId}/url`);
        window.open(data.url, '_blank', 'noopener');
      } catch (err) {
        showError('er-review-error', `Could not open the document: ${err.message}`);
      }
    });

    body.querySelector('#er-review-supplier').addEventListener('change', async (e) => {
      const sup = state.erSuppliers.find(s => s.id === Number(e.target.value));
      if (!sup) return;
      // Re-match under the corrected supplier: aliases + duplicates re-run.
      // mergeRematch keeps exclusions and agreeing picks; forceKey binding
      // disarms any duplicate override for the old supplier automatically.
      intake.supplierId = sup.id;
      intake.extraction.supplier_name = sup.name;
      await erRunMatch();
    });

    // Audit fix 4: header edits persist in state immediately; a reference
    // change re-runs matching so the duplicate warning tracks the real pair.
    body.querySelector('#er-review-reference').addEventListener('input', (e) => {
      intake.reference = e.target.value;
    });
    body.querySelector('#er-review-reference').addEventListener('change', () => { erRunMatch(); });
    body.querySelector('#er-review-date').addEventListener('change', (e) => {
      intake.expectedDate = e.target.value;
    });

    const createBtn = body.querySelector('#er-review-create-supplier');
    if (createBtn) {
      createBtn.addEventListener('click', async () => {
        createBtn.disabled = true;
        try {
          await fetchSalesAPI('/suppliers', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: intake.extraction.supplier_name }),
          });
          await loadErSuppliers();
          await erRunMatch();
        } catch (err) {
          const d = apiErrorDetail(err) || {};
          showError('er-review-error', (d.detail && d.detail.message) || d.message || err.message);
          createBtn.disabled = false;
        }
      });
    }

    const rematchBtn = body.querySelector('#er-review-rematch');
    if (rematchBtn) rematchBtn.addEventListener('click', () => { erRunMatch(); });
    body.querySelector('#er-review-back').addEventListener('click', () => { erResetIntake(); });
    body.querySelector('#er-review-approve').addEventListener('click', erApprove);

    body.querySelectorAll('.er-line-include').forEach(cb => cb.addEventListener('change', (e) => {
      intake.lines[Number(e.target.dataset.i)].include = e.target.checked;
      renderErReview();
    }));
    body.querySelectorAll('.er-line-qty').forEach(inp => inp.addEventListener('change', (e) => {
      ERIntake.applyQuantityChange(intake.lines[Number(e.target.dataset.i)], e.target.value);
      renderErReview();
    }));
    body.querySelectorAll('.er-line-unit').forEach(inp => inp.addEventListener('change', (e) => {
      // Audit fix 3: a real unit change invalidates the conversion + pounds.
      ERIntake.applyUnitChange(intake.lines[Number(e.target.dataset.i)], e.target.value);
      renderErReview();
    }));
    body.querySelectorAll('.er-line-savealias').forEach(cb => cb.addEventListener('change', (e) => {
      ERIntake.applySaveAliasToggle(intake.lines[Number(e.target.dataset.i)], e.target.checked);
    }));
    body.querySelectorAll('.er-line-lbper').forEach(inp => inp.addEventListener('change', (e) => {
      ERIntake.applyLbPerUnitChange(intake.lines[Number(e.target.dataset.i)], e.target.value);
      renderErReview();
    }));
    body.querySelectorAll('.er-line-qtylb').forEach(inp => inp.addEventListener('change', (e) => {
      ERIntake.applyQtyLbOverride(intake.lines[Number(e.target.dataset.i)], e.target.value);
      renderErReview();
    }));

    function pickLineProduct(i, pid, name, sku) {
      ERIntake.applyProductPick(intake.lines[i], { product_id: pid, name, odoo_code: sku });
      renderErReview();
    }

    body.querySelectorAll('.er-line-change').forEach(btn => btn.addEventListener('click', (e) => {
      ERIntake.clearChosen(intake.lines[Number(e.target.dataset.i)]);
      renderErReview();
    }));
    body.querySelectorAll('.er-line-suggest').forEach(a => a.addEventListener('click', (e) => {
      e.preventDefault();
      pickLineProduct(Number(a.dataset.i), a.dataset.pid, a.dataset.name, a.dataset.sku);
    }));
    body.querySelectorAll('.er-line-search').forEach(inp => {
      let timer;
      inp.addEventListener('input', () => {
        clearTimeout(timer);
        const i = Number(inp.dataset.i);
        const q = inp.value.trim();
        timer = setTimeout(async () => {
          const box = document.getElementById(`er-line-results-${i}`);
          if (!q) { box.classList.add('hidden'); return; }
          try {
            const data = await fetchSalesAPI('/products/search?q=' + encodeURIComponent(q));
            const products = (data.products || []).slice(0, 8);
            box.innerHTML = products.length
              ? products.map(p => `<div class="er-product-option" data-pid="${p.id}" data-name="${escAttr(p.name)}" data-sku="${escAttr(p.odoo_code || '')}">${escHtml(p.name)}${p.odoo_code ? ` <span class="er-sku">${escHtml(p.odoo_code)}</span>` : ''}</div>`).join('')
              : '<div class="er-product-option er-product-none">No products found</div>';
            box.classList.remove('hidden');
            box.querySelectorAll('.er-product-option[data-pid]').forEach(opt => {
              opt.addEventListener('click', () => pickLineProduct(i, opt.dataset.pid, opt.dataset.name, opt.dataset.sku));
            });
          } catch (err) {
            box.innerHTML = `<div class="er-product-option er-product-none">Search failed: ${escHtml(err.message)}</div>`;
            box.classList.remove('hidden');
          }
        }, 250);
      });
    });
  }

  async function erApprove() {
    await FLDashboard.ready;
    if(FLDashboard.writesEnabled)return location.assign(FLReceipts.page('office.html',{action:'approve_er',document:state.erIntake.documentId}));
    const intake = state.erIntake;
    hideError('er-review-error');
    if (intake.matching) { showError('er-review-error', 'Matching is still running — one moment.'); return; }
    // Audit-2 fix 4a: after a failed re-match nothing on screen is trusted
    // until a match against the current supplier/reference succeeds.
    if (intake.matchStale) { showError('er-review-error', 'The last matching attempt failed — retry matching before approving.'); return; }
    const supplierId = intake.supplierId;
    if (!supplierId) { showError('er-review-error', 'Pick a supplier before approving.'); return; }
    const included = intake.lines.filter(l => l.include);
    const bad = included.find(l => !ERIntake.lineApprovable(l));
    if (!included.length || bad) {
      showError('er-review-error', 'Every included line needs a product and a positive expected-lb value.');
      return;
    }
    const reference = (intake.reference || '').trim() || null;
    // Audit fix 4: force only for the exact pair the 409 was reviewed under.
    const force = intake.forceKey != null
      && intake.forceKey === ERIntake.forceKey(supplierId, reference);
    const btn = document.getElementById('er-review-approve');
    btn.disabled = true;
    btn.textContent = 'Creating…';
    try {
      const data = await fetchSalesAPI('/expected-receipts/extract/approve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          document_id: intake.documentId,
          supplier_id: supplierId,
          reference_number: reference,
          expected_date: intake.expectedDate || null,
          force,
          // Audit fix 3: save_alias comes from the per-line checkbox, and the
          // conversion rides along only when it explains the approved pounds.
          lines: included.map(ERIntake.approveLinePayload),
        }),
      });
      closeErModal();
      await refreshExpectedReceipts();
    } catch (e) {
      const raw = apiErrorDetail(e) || {};
      const d = raw.detail || raw;
      if (d.error_code === 'DUPLICATE_REFERENCE') {
        // Arm force for THIS pair: the button re-renders as "create anyway"
        // and disarms itself if the supplier or reference changes.
        intake.forceKey = ERIntake.forceKey(supplierId, reference);
        renderErReview();
        showError('er-review-error', d.message || 'Duplicate reference — approve again to create anyway.');
      } else {
        showError('er-review-error', d.message || e.message);
        btn.disabled = false;
        btn.textContent = `Approve — create ${included.length} purchase order(s)`;
      }
    }
  }

  function initErDropzone() {
    const zone = document.getElementById('er-dropzone');
    const input = document.getElementById('er-file-input');
    document.getElementById('er-file-browse').addEventListener('click', () => input.click());
    input.addEventListener('change', () => erHandleFile(input.files[0]));
    ['dragover', 'dragenter'].forEach(ev => zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.add('er-dragover');
    }));
    ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.remove('er-dragover');
    }));
    zone.addEventListener('drop', (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      erHandleFile(file);
    });
    // Clipboard paste (⌘V) while the modal is open in create mode: a pasted
    // PNG/JPEG screenshot goes through the same upload path as a dropped
    // file, under a stamped name (a clipboard file is just "image.png").
    // Text pastes into the modal's fields are untouched (no image → no-op),
    // and the dropzone is hidden in edit mode and during review, which
    // gates this off there too.
    document.addEventListener('paste', (e) => {
      if (document.getElementById('er-modal-overlay').classList.contains('hidden')) return;
      if (zone.classList.contains('hidden')) return;
      const img = ERIntake.clipboardImageFile(e.clipboardData && e.clipboardData.files);
      if (!img) return;
      e.preventDefault();
      erHandleFile(new File([img], ERIntake.clipboardFilename(new Date(), img.type), { type: img.type }));
    });
  }

  function initExpectedReceipts() {
    initErDropzone();
    document.getElementById('er-status-filter').addEventListener('change', refreshExpectedReceipts);
    document.getElementById('er-refresh-btn').addEventListener('click', refreshExpectedReceipts);
    document.getElementById('er-overdue-only').addEventListener('change', () => { if (state.erLoaded) renderExpectedReceipts(); });
    let t;
    document.getElementById('er-text-filter').addEventListener('input', () => {
      clearTimeout(t);
      t = setTimeout(() => { if (state.erLoaded) renderExpectedReceipts(); }, 200);
    });
    document.getElementById('er-new-btn').addEventListener('click', () => openErModal(null));
    document.getElementById('er-modal-close').addEventListener('click', closeErModal);
    document.getElementById('er-cancel-btn').addEventListener('click', closeErModal);
    document.getElementById('er-modal-overlay').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) closeErModal();
    });
    document.getElementById('er-save-btn').addEventListener('click', saveEr);
    ['er-qty', 'er-supplier'].forEach(id => {
      document.getElementById(id).addEventListener('input', updateErSaveState);
      document.getElementById(id).addEventListener('change', updateErSaveState);
    });
    // Surface a bad quantity on blur rather than at commit (IMP-006).
    document.getElementById('er-qty').addEventListener('blur', (e) => {
      const read = readNumericInput(e.target);
      if (!read.empty && !read.valid) {
        showError('er-modal-error', 'Expected qty must be a number \u2014 "' + e.target.value + '" is not. Enter digits only, e.g. 2000.');
      } else {
        hideError('er-modal-error');
      }
    });
    document.getElementById('er-product-search').addEventListener('input', (e) => {
      setErProduct(null);
      clearTimeout(state.erProductTimer);
      const q = e.target.value.trim();
      state.erProductTimer = setTimeout(() => searchErProducts(q), 250);
    });
  }

  // ── Sales-order intake: customer PO → extract → match → review → approve ──
  // Draft review stays here. Office prepares the ticket and records the order.
  state.soIntake = null;
  state.soCustomers = [];

  let soUpload = null;

  function soResetIntake() {
    if (soUpload) URL.revokeObjectURL(soUpload.url);
    soUpload = null;
    document.getElementById('so-preview').replaceChildren();
    state.soIntake = null;
    const status = document.getElementById('so-extract-status');
    status.classList.add('hidden');
    status.innerHTML = '';
    document.getElementById('so-file-input').value = '';
    document.getElementById('so-review-body').classList.add('hidden');
    document.getElementById('so-review-body').innerHTML = '';
    document.getElementById('so-dropzone').classList.remove('hidden', 'er-dragover');
    document.getElementById('so-modal-title').textContent = 'New Sales Order';
    document.querySelector('.so-modal').classList.remove('er-reviewing');
  }

  async function openSoModal() {
    soResetIntake();
    await loadSoCustomers();
    document.getElementById('so-modal-overlay').classList.remove('hidden');
  }

  function closeSoModal() {
    globalThis.FLLayout?.work?.saved(document.getElementById('so-modal-overlay'));
    document.getElementById('so-modal-overlay').classList.add('hidden');
    soResetIntake();
  }

  async function loadSoCustomers() {
    try {
      const data = await fetchSalesAPI('/customers');
      state.soCustomers = data.customers || [];
      if(!state.soIntake)hideError('so-extract-status');
    } catch (e) {
      state.soCustomers = [];
      if(e.accessUnavailable){const el=document.getElementById('so-extract-status');el.classList.remove('hidden');FLDashboard.renderAccess(el,loadSoCustomers);}
    }
  }

  function soExtractStatus(html) {
    const el = document.getElementById('so-extract-status');
    el.innerHTML = html;
    el.classList.remove('hidden');
  }

  async function soHandleFile(file) {
    if (!file) return;
    let mime = (file.type || '').toLowerCase();
    if (mime === 'image/jpg') mime = 'image/jpeg';
    if (!ER_INTAKE_MIMES.includes(mime)) {
      soExtractStatus(`<span class="error-msg">"${escHtml(file.name)}" is not a PNG, JPG, or PDF.</span>`);
      return;
    }
    if (file.size > ER_INTAKE_MAX_BYTES) {
      soExtractStatus(`<span class="error-msg">"${escHtml(file.name)}" is over the 15 MB limit.</span>`);
      return;
    }
    if (soUpload) URL.revokeObjectURL(soUpload.url);
    globalThis.FLLayout?.work?.watch(document.getElementById('so-modal-overlay'), () => soUpload);
    const upload = soUpload = {url:URL.createObjectURL(file), mime};
    soExtractStatus(`Uploading <strong>${escHtml(file.name)}</strong>… (nothing is created yet)`);
    const form = new FormData();
    form.append('file', file, file.name);
    let uploaded;
    try {
      uploaded = await fetchSalesAPI('/sales/orders/extract', { method: 'POST', body: form, timeoutMs: ER_UPLOAD_TIMEOUT_MS });
    } catch (e) {
      if (upload !== soUpload) return;
      if (FL.isStall(e)) {
        soExtractStatus('<span class="error-msg">Upload timed out. Drop the same file again to resume.</span>');
        return;
      }
      const d = (apiErrorDetail(e) || {}).detail || apiErrorDetail(e) || {};
      soExtractStatus(`<span class="error-msg">Upload failed: ${escHtml((d.message || e.message || '').slice(0, 300))}</span>`);
      return;
    }
    if (soUpload === upload) await soRunExtraction(uploaded.document_id, uploaded.already_seen);
  }

  async function soRunExtraction(documentId, alreadySeen) {
    const upload = soUpload;
    soExtractStatus(`Reading document #${documentId} with the extraction model… (can take up to ~90 seconds; nothing is created yet)`);
    try {
      const data = await fetchSalesAPI(`/purchase-documents/${documentId}/extract`, { method: 'POST', timeoutMs: ER_EXTRACT_TIMEOUT_MS });
      if (alreadySeen) data.already_seen = true;
      if (upload === soUpload) await soStartReview(data);
    } catch (e) {
      if (upload !== soUpload) return;
      const d = (apiErrorDetail(e) || {}).detail || apiErrorDetail(e) || {};
      soExtractStatus(
        `<span class="error-msg">${escHtml((d.message || e.message || 'Extraction failed.').slice(0, 300))}</span>` +
        `<button type="button" class="btn-sm so-retry-btn" data-doc-id="${documentId}">Retry extraction</button>`);
      document.querySelector('#so-extract-status .so-retry-btn').addEventListener('click', () => soRunExtraction(documentId, alreadySeen));
    }
  }

  async function soStartReview(extractResponse) {
    state.soIntake = {
      documentId: extractResponse.document_id,
      mime: soUpload.mime,
      alreadySeen: !!extractResponse.already_seen,
      extraction: extractResponse.extraction,
      match: null,
      lines: [],
      customerId: null,
      customerPo: extractResponse.extraction.po_number || '',
      orderDate: extractResponse.extraction.document_date || '',
      shipDate: extractResponse.extraction.requested_ship_date || '',
      poolIds: new Set(),
      forceKey: null,
      matchSeq: 0,
      matching: false,
      matchStale: false,
      matchOpts: null,
    };
    soExtractStatus(`Extracted ${extractResponse.extraction.lines.length} line(s). Matching against the ledger…`);
    soPreview(soUpload.url, soUpload.mime);
    await soRunMatch();
  }

  function soPreview(url, mime) {
    const pdf = mime === 'application/pdf';
    const view = document.createElement(pdf ? 'iframe' : 'img');
    view.title = view.alt = 'Customer purchase order';
    view.src = pdf ? url + '#view=FitH&toolbar=0' : url;
    document.getElementById('so-preview').replaceChildren(view);
  }

  async function soResumeReview(review) {
    let saved;
    try { saved = JSON.parse(sessionStorage.getItem('fl-edit-po') || 'null'); }
    catch (_) { return; }
    if (!saved || saved.review !== review) return;
    sessionStorage.removeItem('fl-edit-po');
    await openSoModal();
    globalThis.FLLayout?.work?.mark(document.getElementById('so-modal-overlay'));
    const intake = state.soIntake = saved.intake;
    intake.poolIds = new Set(intake.match.prior_sales_product_ids || []);
    renderSoReview();
    document.dispatchEvent(new Event('change'));
    try {
      const data = await fetchSalesAPI(`/purchase-documents/${intake.documentId}/url`);
      if (intake === state.soIntake) soPreview(data.url, intake.mime);
    } catch (_) {
      if (intake === state.soIntake) showError('so-review-error', 'Preview unavailable. Use View file to try again.');
    }
  }

  /* opts.preserveResolved: the counterparty did not change (PO-number edit —
     only the duplicate check needs re-running), so reviewed lines are kept.
     The option is remembered so "Retry matching" after a failure re-runs the
     same kind of match. */
  async function soRunMatch(opts) {
    const intake = state.soIntake;
    if (!intake) return;
    if (opts !== undefined) intake.matchOpts = opts || null;
    const preserveResolved = Boolean(intake.matchOpts && intake.matchOpts.preserveResolved);
    const seq = ++intake.matchSeq;
    intake.matching = true;
    ERIntake.lockLines(intake.lines);
    if (intake.lines.length) renderSoReview();
    try {
      // Match the original wording. Keep unsaved inputs (including an
      // incomplete quantity) locally through the duplicate check.
      const match = await fetchSalesAPI('/sales/orders/match', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ extraction: {
          ...intake.extraction,
          po_number: (intake.customerPo || '').trim() || null,
        } }),
      });
      if (state.soIntake !== intake || seq !== intake.matchSeq) return; // stale response — discard
      intake.match = match;
      const previousCustomer = intake.customerId;
      intake.customerId = match.customer.match ? match.customer.match.customer_id : null;
      intake.poolIds = new Set(match.prior_sales_product_ids || []);
      intake.lines = ERIntake.soMergeRematch(intake.lines, match.lines, {
        preserveResolved: preserveResolved && previousCustomer === intake.customerId,
      });
      intake.matching = false;
      intake.matchStale = false;
      renderSoReview();
    } catch (e) {
      if (state.soIntake !== intake || seq !== intake.matchSeq) return;
      intake.matching = false;
      intake.matchStale = true;
      // A failed PO-only re-match leaves the line data valid (same customer):
      // just unlock. A failed customer re-match leaves it stale: reset.
      intake.lines = preserveResolved
        ? ERIntake.unlockLines(intake.lines)
        : intake.lines.map(l => ({...l, chosen:null, caseSize:null, candidates:[], approved:false, matching:false}));
      if (intake.lines.length) {
        renderSoReview();
        showError('so-review-error', preserveResolved
          ? `Matching failed: ${(e.message || '').slice(0, 300)} — the duplicate check could not re-run for the new PO number; press Retry matching before approving.`
          : `Matching failed: ${(e.message || '').slice(0, 300)} — line matches were reset; fix the connection and re-select the customer (or press Retry matching) before approving.`);
      } else {
        soExtractStatus(`<span class="error-msg">Matching failed: ${escHtml(e.message.slice(0, 300))}</span>`);
      }
    }
  }

  function soLineCard(line, i, intake) {
    const source = intake.extraction.lines[i];
    const disabled = intake.matching || intake.matchStale || !line.include ? 'disabled' : '';
    const edit = line.editing;
    const product = line.chosen;
    const number = (field, label, value, readOnly = false) => `
      <label>${label}<input type="number" min="0" step="any" data-field="${field}"
        value="${value ?? ''}" ${readOnly ? 'readonly' : ''} ${disabled}></label>`;
    const suggestions = line.candidates.filter(c => c.product_id !== product?.product_id);
    const picker = `<div class="so-picker">
      <label>${product ? 'Find a different product' : 'Choose a product'}
        <input type="search" class="so-line-search" value="${escAttr(line.search)}" autocomplete="off" placeholder="Search by name or code" ${disabled}>
      </label>
      <div class="so-results" aria-live="polite"></div>
      ${suggestions.map(c => `<button type="button" class="btn-sm so-line-suggest" data-pid="${c.product_id}" ${disabled}>${escHtml(c.name)} ${escHtml(c.odoo_code)}</button>`).join('')}
    </div>`;
    const status = !line.include ? 'Excluded' : line.approved ? 'Approved' : !product ? 'Choose a product' : 'Please confirm';
    const basis = ERIntake.soPriceBasis(source.unit);
    const price = source.unit_price == null ? '' : ` · $${source.unit_price.toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:4})} ${basis === 'per_case' ? 'per case' : basis === 'per_lb' ? 'per lb' : '(check price unit)'}`;
    return `<section class="er-line-card so-po-line" data-line="${i}" aria-label="Line ${i+1}">
      <div class="so-po-top"><strong>Line ${i+1}</strong>
        <span class="so-po-status${line.approved ? ' is-approved' : ''}">${status}</span>
      </div>
      <div class="so-po-original">PO reads &nbsp;${escHtml(line.customer_item_code)} ${escHtml(line.vendor_description)}
        · ${source.quantity.toLocaleString('en-US', {maximumFractionDigits: 4})} ${escHtml(source.unit || '(unit unclear)')}${price}</div>
      <div class="so-summary" aria-live="polite"></div>
      ${product?.odoo_code ? `<div class="er-sku">Product code ${escHtml(product.odoo_code)}</div>` : ''}
      <div class="so-order-price"></div>
      ${ERIntake.soPrivateLabelWarning(line) ? '<div class="er-dup-banner">Private label — first sale to this customer. Check the product.</div>' : ''}
      <div id="so-details-${i}" ${edit ? '' : 'hidden'}>
        ${edit ? picker : ''}
        <div class="so-po-fields">
          ${number('quantity', 'Quantity', line.quantity)}
          <label>Unit<select data-field="unit" ${disabled}>
            <option value="">Choose unit</option>
            <option value="cases" ${line.unit === 'cases' ? 'selected' : ''}>Cases</option>
            <option value="lb" ${line.unit === 'lb' ? 'selected' : ''}>Pounds</option>
          </select></label>
          ${number('caseSize', 'Lb per case', line.caseSize, product?.case_size_lb > 0)}
          <label>Order LB<output class="so-line-lb"></output></label>
          ${number('unit_price', 'Price ($)', line.unit_price)}
          <label>Price unit<select data-field="priceBasis" ${disabled}>
            <option value="unclear">Choose price unit</option>
            <option value="per_lb" ${line.priceBasis === 'per_lb' ? 'selected' : ''}>Per lb</option>
            <option value="per_case" ${line.priceBasis === 'per_case' ? 'selected' : ''}>Per case</option>
          </select></label>
        </div>
      </div>
      ${!edit && !product ? picker : ''}
      <div class="so-po-problems"></div>
      <div class="so-po-actions">
        <label><input type="checkbox" class="so-line-include" ${line.include ? 'checked' : ''} ${intake.matching ? 'disabled' : ''}> Include</label>
        <button type="button" class="btn-sm so-line-change" aria-expanded="${edit}" aria-controls="so-details-${i}" ${disabled}>${edit ? 'Hide details' : 'Change'}</button>
        <button type="button" class="btn-refresh so-line-approve">${line.approved ? 'Approved' : 'Approve'}</button>
      </div>
      ${line.vendor_description.trim() || line.customer_item_code?.trim() ? `<label class="so-remember"><input type="checkbox" class="so-line-savealias"
        ${line.save_alias ? 'checked' : ''} ${disabled}> Remember this wording for this customer when the order is created</label>` : ''}
    </section>`;
  }

  function soRefreshTotals(intake) {
    const body = document.getElementById('so-review-body');
    let total = 0;
    body.querySelectorAll('.so-po-line').forEach((card, i) => {
      const line = intake.lines[i];
      const {problems, pounds, summary} = ERIntake.soReview(line);
      if (line.include && pounds) total += pounds;
      card.querySelector('.so-summary').textContent = summary || line.chosen?.name || '';
      const source = intake.extraction.lines[i];
      const priceChanged = line.unit_price !== source.unit_price || line.priceBasis !== ERIntake.soPriceBasis(source.unit);
      card.querySelector('.so-order-price').textContent = !priceChanged || !summary ? ''
        : line.unit_price == null ? 'No price on this order line'
        : `Order price $${line.unit_price.toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:4})} ${line.priceBasis === 'per_case' ? 'per case' : 'per lb'}`;
      card.querySelector('.so-line-lb').textContent = pounds?.toLocaleString('en-US', {maximumFractionDigits:4}) || '—';
      card.querySelector('.so-po-problems').textContent = !line.include || !problems.length ? ''
        : (!line.editing && line.chosen ? 'Select Change. ' : '') + problems.join('. ');
      card.querySelector('.so-line-approve').disabled = !line.include || line.approved || !intake.customerId
        || intake.matching || intake.matchStale || problems.length > 0;
    });
    const missing = ERIntake.soBlockers(intake);
    body.querySelector('.er-review-blockers').textContent = missing.join(' · ');
    body.querySelector('.er-review-totals').textContent = total.toLocaleString('en-US', {maximumFractionDigits:4}) + ' lb total';
    body.querySelector('#so-review-approve').disabled = missing.length > 0;
  }

  function renderSoReview() {
    const intake = state.soIntake;
    const body = document.getElementById('so-review-body');
    document.getElementById('so-dropzone').classList.add('hidden');
    document.querySelector('.so-modal').classList.add('er-reviewing');
    document.getElementById('so-modal-title').textContent = 'Review Customer PO';
    document.getElementById('so-extract-status').classList.add('hidden');

    const ex = intake.extraction;
    const dis = intake.matching ? 'disabled' : '';
    const custMatch = intake.match.customer;
    const customers = state.soCustomers.slice();
    if (custMatch.match && !customers.some(c => c.id === intake.customerId)) {
      customers.push({id:intake.customerId, name:custMatch.match.name});
    }
    const customerOptions = [`<option value="" disabled ${intake.customerId ? '' : 'selected'}>Choose a customer</option>`]
      .concat(customers.map(c =>
        `<option value="${c.id}" ${intake.customerId === c.id ? 'selected' : ''}>${escHtml(c.name)}</option>`))
      .join('');
    // Ruling 6: no create-customer in V1 — pick an existing one or cancel.
    const customerHint = custMatch.match
      ? ''
      : `<div class="er-lb-missing">No customer matches "${escHtml(ex.customer_name)}".` +
        (custMatch.candidates.length ? ` Close: ${custMatch.candidates.map(c => escHtml(c.name)).join(', ')}.` : '') +
        ` Choose an existing customer or add a new customer in Office.</div>`;

    const dup = intake.match.duplicate_warning;
    const dupBanner = dup ? `
      <div class="er-dup-banner">&#9888;&#65039; Possible duplicate: this customer already has
        ${dup.existing.map(x => `${escHtml(x.order_number)} (${SOList.number(x.total_lb)} lb)`).join(', ')}
        with PO "${escHtml(intake.customerPo || '')}". Approving will ask you to confirm.
      </div>` : '';

    const rows = intake.lines.map((line, i) => soLineCard(line, i, intake)).join('');
    const forceArmed = intake.forceKey != null
      && intake.forceKey === ERIntake.forceKey(intake.customerId, intake.customerPo);

    body.innerHTML = `
      <div class="er-review-doc-meta">
        Document #${intake.documentId}${ex.document_date ? ` · dated ${escHtml(ex.document_date)}` : ''}
        · <a href="#" id="so-review-view-doc">View file</a>
        ${intake.alreadySeen ? ' · <strong>this exact file was uploaded before</strong>' : ''}
      </div>
      ${dupBanner}
      <div class="er-review-header">
        <div class="form-group">
          <label for="so-review-customer">Customer</label>
          <select id="so-review-customer" ${dis}>${customerOptions}</select>
          ${customerHint}
        </div>
        <div class="form-group">
          <label for="so-review-po">Customer PO #</label>
          <input type="text" id="so-review-po" required value="${escAttr(intake.customerPo || '')}" ${dis}>
        </div>
        <div class="form-group">
          <label for="so-review-order-date">Order date</label>
          <input type="date" id="so-review-order-date" value="${escAttr(intake.orderDate || '')}" ${dis}>
        </div>
        <div class="form-group">
          <label for="so-review-ship-date">Ship by</label>
          <input type="date" id="so-review-ship-date" value="${escAttr(intake.shipDate || '')}" ${dis}>
        </div>
      </div>
      <div class="er-line-cards">${rows}</div>
      <div id="so-review-error" class="error-msg hidden"></div>
      <div class="er-review-footer">
        <div class="so-ready" aria-live="polite">
          <span class="er-review-totals"></span>
          <div class="er-review-blockers" id="so-missing"></div>
        </div>
        <span>
          ${intake.matchStale ? '<button type="button" id="so-review-rematch" class="btn-sm">Retry matching</button>' : ''}
          <button type="button" id="so-review-back" class="btn-sm">Start over</button>
          <button type="button" id="so-review-approve" class="btn-refresh er-approve-btn${forceArmed ? ' er-force-armed' : ''}" aria-describedby="so-missing" disabled>
            ${forceArmed ? 'Create anyway — duplicates exist' : FLDashboard.writesEnabled ? 'Review order in Office' : 'Create order'}
          </button>
        </span>
      </div>`;
    body.classList.remove('hidden');
    soWireReviewEvents();
  }

  function soWireReviewEvents() {
    const intake = state.soIntake;
    const body = document.getElementById('so-review-body');

    body.querySelector('#so-review-view-doc').addEventListener('click', async (e) => {
      e.preventDefault();
      try {
        const data = await fetchSalesAPI(`/purchase-documents/${intake.documentId}/url`);
        window.open(data.url, '_blank', 'noopener');
      } catch (err) {
        showError('so-review-error', `Could not open the document: ${err.message}`);
      }
    });

    body.querySelector('#so-review-customer').addEventListener('change', async (e) => {
      const cust = state.soCustomers.find(c => c.id === Number(e.target.value));
      if (!cust) return;
      // Re-check products and duplicates for the new customer.
      intake.forceKey = null;
      intake.customerId = cust.id;
      intake.extraction.customer_name = cust.name;
      await soRunMatch(null);
    });

    body.querySelector('#so-review-po').addEventListener('input', (e) => {
      intake.forceKey = null;
      intake.customerPo = e.target.value;
      soRefreshTotals(intake);
    });
    // A PO-number edit only changes the duplicate check — the customer is the
    // same, so resolved lines (human picks included) are kept (finding 1).
    body.querySelector('#so-review-po').addEventListener('change', () => { soRunMatch({ preserveResolved: true }); });
    body.querySelector('#so-review-order-date').addEventListener('change', (e) => {
      intake.orderDate = e.target.value;
    });
    body.querySelector('#so-review-ship-date').addEventListener('change', (e) => {
      intake.shipDate = e.target.value;
    });

    const rematchBtn = body.querySelector('#so-review-rematch');
    if (rematchBtn) rematchBtn.addEventListener('click', () => { soRunMatch(); });
    body.querySelector('#so-review-back').addEventListener('click', () => { soResetIntake(); });
    body.querySelector('#so-review-approve').addEventListener('click', soApprove);

    body.querySelectorAll('.so-po-line').forEach((card, i) => {
      const line = intake.lines[i];
      const change = changes => {
        ERIntake.soChange(line, changes);
        renderSoReview();
      };
      card.querySelector('.so-line-include').onchange = e => change({include: e.target.checked});
      const remember = card.querySelector('.so-line-savealias');
      if (remember) remember.onchange = e => change({save_alias: e.target.checked});
      card.querySelector('.so-line-change').onclick = () => change({editing: !line.editing, search: ''});
      card.querySelector('.so-line-approve').onclick = () => {
        if (line.matching || ERIntake.soReview(line).problems.length) return;
        line.approved = true;
        line.editing = false;
        renderSoReview();
      };
      // Update the readback without replacing a focused input or swallowing
      // the click that moves focus straight from a numeric field to Approve.
      card.querySelectorAll('[data-field]').forEach(input => {
        input.oninput = () => {
          const value = input.type === 'number'
            ? input.validity.badInput ? NaN : input.value === '' ? null : input.valueAsNumber
            : input.value;
          ERIntake.soChange(line, {[input.dataset.field]: value});
          soRefreshTotals(intake);
        };
      });
      card.querySelectorAll('.so-line-suggest').forEach(button => {
        button.onclick = () => change({chosen: line.candidates.find(c => c.product_id === Number(button.dataset.pid))});
      });
      const search = card.querySelector('.so-line-search');
      if (!search) return;
      const box = card.querySelector('.so-results');
      let timer;
      search.oninput = () => {
        clearTimeout(timer);
        const q = search.value.trim();
        ERIntake.soChange(line, {search:search.value});
        soRefreshTotals(intake);
        box.replaceChildren();
        if (!q) return;
        timer = setTimeout(async () => {
          if (!card.isConnected) return;
          try {
            const data = await fetchSalesAPI('/products/search?q=' + encodeURIComponent(q));
            if (!card.isConnected || search.value.trim() !== q) return;
            const products = (data.products || [])
              .map(p => ({...p, product_id:p.id, prior_sales:intake.poolIds.has(p.id)}))
              .sort((a, b) => Number(b.prior_sales) - Number(a.prior_sales)).slice(0, 8);
            box.replaceChildren();
            if (!products.length) box.textContent = 'No products found. Try another name or code.';
            for (const product of products) {
              const option = document.createElement('button');
              option.type = 'button';
              option.className = 'btn-sm';
              option.textContent = [product.name, product.odoo_code,
                ERIntake.soPrivateLabelWarning({chosen:product}) ? 'Private label — first sale' : ''].filter(Boolean).join(' · ');
              option.onclick = () => change({chosen: product});
              box.append(option);
            }
          } catch (err) {
            if (search.value.trim() === q) box.textContent = 'Search failed. ' + err.message;
          }
        }, 250);
      };
      if (line.search && !search.disabled) search.oninput();
    });
    soRefreshTotals(intake);
  }

  async function soApprove() {
    const intake = state.soIntake;
    await FLDashboard.ready;
    if (!intake || intake !== state.soIntake || ERIntake.soBlockers(intake).length) return;
    const payload = {
      document_id: intake.documentId, customer_id: intake.customerId,
      customer_po: intake.customerPo.trim(), order_date: intake.orderDate || null,
      requested_ship_date: intake.shipDate || null,
      lines: intake.lines.filter(l => l.include).map(ERIntake.soApproveLinePayload),
    };
    hideError('so-review-error');
    const btn = document.getElementById('so-review-approve');
    btn.disabled = true;
    if (FLDashboard.writesEnabled) {
      // Hand the exact reviewed lines to Office once. No PO text in URLs,
      // and no second extraction or bypass of the normal draft and Record.
      try {
        const review = crypto.randomUUID();
        sessionStorage.setItem('fl-reviewed-po', JSON.stringify({review, payload, intake}));
        const target = FLReceipts.page('office.html', {action:'approve_so', document:intake.documentId, review});
        location.assign(globalThis.FLLayout?.url(target) || target);
      } catch (_) {
        showError('so-review-error', 'Could not open the draft. Allow storage in this tab and try again.');
        btn.disabled = false;
      }
      return;
    }
    const force = intake.forceKey === ERIntake.forceKey(payload.customer_id, payload.customer_po);
    btn.textContent = 'Creating…';
    try {
      const data = await fetchSalesAPI('/sales/orders/extract/approve', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({...payload, force}),
      });
      closeSoModal();
      await refreshOrders();
      if (data.warnings?.length) showError('orders-error', `${data.order_number} created. ${data.warnings.join(' ')}`);
    } catch (e) {
      const d = apiErrorDetail(e) || {};
      if (d.error_code === 'DUPLICATE_PO') {
        intake.forceKey = ERIntake.forceKey(payload.customer_id, payload.customer_po);
        renderSoReview();
        showError('so-review-error', 'This customer already has an order with this PO. Check it before creating another.');
      } else {
        showError('so-review-error', d.message || e.message);
        btn.disabled = false;
        btn.textContent = 'Create order';
      }
    }
  }

  function initSalesOrderIntake() {
    const edit = new URLSearchParams(location.search).get('editPO');
    if (edit) soResumeReview(edit);
    const zone = document.getElementById('so-dropzone');
    const input = document.getElementById('so-file-input');
    document.getElementById('so-new-btn').addEventListener('click', openSoModal);
    document.getElementById('so-modal-close').addEventListener('click', closeSoModal);
    document.getElementById('so-modal-overlay').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) closeSoModal();
    });
    document.getElementById('so-file-browse').addEventListener('click', () => input.click());
    input.addEventListener('change', () => soHandleFile(input.files[0]));
    ['dragover', 'dragenter'].forEach(ev => zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.add('er-dragover');
    }));
    ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.remove('er-dragover');
    }));
    zone.addEventListener('drop', (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      soHandleFile(file);
    });
    // Clipboard paste (⌘V) while the SO modal shows its dropzone — same
    // stamped-name upload path as the ER modal.
    document.addEventListener('paste', (e) => {
      if (document.getElementById('so-modal-overlay').classList.contains('hidden')) return;
      if (zone.classList.contains('hidden')) return;
      const img = ERIntake.clipboardImageFile(e.clipboardData && e.clipboardData.files);
      if (!img) return;
      e.preventDefault();
      soHandleFile(new File([img], ERIntake.clipboardFilename(new Date(), img.type), { type: img.type }));
    });
  }

  // ── Supplies ──

  const SUPPLY_CATEGORIES = new Set(['ingredient', 'packaging', 'consumable']);

  function supplyItemsForTab(tab = state.supplies.inventoryTab, includeArchived = false) {
    const seen = new Set();
    return state.supplies.inventory.filter(item => {
      if (!SUPPLY_CATEGORIES.has(item.category) || seen.has(item.product_id)) return false;
      // Archived (products.active=false): hidden and never counted as low stock.
      if (item.active === false && !includeArchived) return false;
      seen.add(item.product_id);
      if (tab === 'low') return item.is_low;
      if (tab === 'ingredients') return item.category === 'ingredient';
      if (tab === 'packaging') return item.category === 'packaging' || item.category === 'consumable';
      return true;
    });
  }

  function updateSupplyLowStockBadges() {
    const definitions = [
      ['ingredients', 'supplies-low-ingredients', 'low-stock ingredients'],
      ['packaging', 'supplies-low-packaging', 'low-stock packaging items'],
      ['all', 'supplies-low-all', 'low-stock ingredient or supply items'],
    ];
    definitions.forEach(([tab, id, label]) => {
      const count = supplyItemsForTab(tab).filter(item => item.is_low).length;
      const badge = document.getElementById(id);
      badge.textContent = String(count);
      badge.setAttribute('aria-label', `${count} ${label}`);
    });
    renderAttentionStrip();
  }

  function populateSupplyProductSelector() {
    const select = document.getElementById('supply-request-product');
    const selected = select.value;
    const options = state.supplies.inventory
      .filter(item => SUPPLY_CATEGORIES.has(item.category) && item.active !== false)
      .map(item => `<option value="${item.product_id}">${escHtml(item.name)}</option>`)
      .join('');
    select.innerHTML = '<option value="">Select a product...</option>' + options +
      '<option value="__other__">Product not listed</option>';
    if ([...select.options].some(option => option.value === selected)) select.value = selected;
  }

  function updateStockLevelsLink(available) {
    const link = document.getElementById('stock-levels-link');
    link.hidden = available !== true;
    // The navigation's display:flex overrides the browser's default [hidden] rule.
    link.style.display = link.hidden ? 'none' : '';
  }

  async function refreshSuppliesInventory({ headers } = {}) {
    const latest = beginLoad('supplies-inventory-error');
    hideError('supplies-inventory-error');
    const container = document.getElementById('supplies-inventory-table');
    if (!state.supplies.inventoryLoaded) {
      container.innerHTML = '<div class="loading-indicator">Loading supplies...</div>';
    }
    try {
      const [inventoryResult, expectedReceiptsResult] = await Promise.allSettled([
        fetchSalesAPI('/supplies/inventory', { headers }),
        fetchSalesAPI('/expected-receipts?status=open&limit=500', { headers }),
      ]);
      if (!latest()) return;
      if (inventoryResult.status === 'rejected') throw inventoryResult.reason;
      const data = inventoryResult.value;
      updateStockLevelsLink(data.stock_levels_available);
      state.supplies.inventory = (data.items || [])
        .filter(item => SUPPLY_CATEGORIES.has(item.category))
        .sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }) || a.product_id - b.product_id);
      if (expectedReceiptsResult.status === 'fulfilled') {
        state.supplies.expectedReceipts = (expectedReceiptsResult.value.expected_receipts || [])
          .filter(receipt => receipt.status === 'open' && Number(receipt.remaining) > 0);
        state.supplies.expectedReceiptsLoaded = true;
        state.supplies.expectedReceiptsError = null;
      } else {
        state.supplies.expectedReceipts = [];
        state.supplies.expectedReceiptsLoaded = false;
        state.supplies.expectedReceiptsError = supplyApiErrorMessage(expectedReceiptsResult.reason);
      }
      state.supplies.inventoryLoaded = true;
      markRefreshed('supplies-inventory-error');
      populateSupplyProductSelector();
      updateSupplyLowStockBadges();
      renderSuppliesInventory();
    } catch (e) {
      if (!latest()) return;
      updateStockLevelsLink(false);
      container.innerHTML = '';
      if (e.accessUnavailable || (window.FL && window.FL.isStall(e))) showLoadError('supplies-inventory-error', '', e, refreshSuppliesInventory);
      else {
        showError('supplies-inventory-error', 'Failed to load supplies: ' + supplyApiErrorMessage(e));
        setRefreshFailed('supplies-inventory-error', true);
      }
    }
  }

  function supplyLotSortValue(lot) {
    const parsed = Date.parse(lot.lot_date || '');
    return Number.isNaN(parsed) ? Number.POSITIVE_INFINITY : parsed;
  }

  function sortSupplyLots(lots) {
    return [...lots].sort((a, b) =>
      supplyLotSortValue(a) - supplyLotSortValue(b) || Number(a.lot_id || 0) - Number(b.lot_id || 0)
    );
  }

  function renderSupplyFieldList(fields) {
    return '<dl class="supply-detail-fields">' + fields.map(([label, value, cls = '']) =>
      `<div class="supply-detail-field${cls ? ' ' + cls : ''}"><dt>${escHtml(label)}</dt><dd>${value}</dd></div>`
    ).join('') + '</dl>';
  }

  function formatSupplyLotDate(value) {
    if (!value) return '\u2014';
    const datePart = String(value).slice(0, 10);
    return formatDateShort(datePart);
  }

  function openExpectedReceiptsForProduct(productId) {
    return state.supplies.expectedReceipts.filter(receipt => receipt.product_id === productId);
  }

  function renderSupplyExpectedReceiptDetail(product) {
    if (state.supplies.expectedReceiptsError) {
      return `<section class="supply-incoming-detail" aria-label="Incoming purchase orders"><h3>Incoming purchase orders</h3><div class="supply-lot-state supply-lot-error" role="alert">Could not load incoming purchase orders: ${escHtml(state.supplies.expectedReceiptsError)}</div></section>`;
    }
    const receipts = openExpectedReceiptsForProduct(product.product_id);
    if (receipts.length === 0) return '';
    return '<section class="supply-incoming-detail" aria-label="Incoming purchase orders"><h3>Incoming purchase orders</h3><div class="supply-lot-list">' + receipts.map(receipt =>
      `<article class="supply-lot-card supply-incoming-card" aria-label="Purchase order ${escAttr(receipt.reference_number || String(receipt.id))}">` +
        renderSupplyFieldList([
          ['Supplier', escHtml(receipt.supplier_name || '\u2014')],
          ['Quantity remaining', `<span class="supply-lot-remaining">${fmtWt(receipt.remaining)} lb</span>`, 'supply-detail-field-quantity'],
          ['Expected date', escHtml(formatSupplyLotDate(receipt.expected_date))],
          ['Reference', `<span class="supply-reference">${escHtml(receipt.reference_number || '\u2014')}</span>`],
        ]) +
      '</article>'
    ).join('') + '</div></section>';
  }

  function renderSupplyLotDetail(product) {
    const cached = state.supplies.lotCache[product.product_id];
    if (!cached || cached.status === 'loading') {
      return '<div class="loading-indicator supply-lot-state">Loading FIFO lots...</div>';
    }
    if (cached.status === 'error') {
      return `<div class="supply-lot-state supply-lot-error" role="alert">Could not load lots: ${escHtml(cached.message)}</div>`;
    }
    if (cached.lots.length === 0) {
      return '<div class="supply-lot-state">No lots on hand</div>';
    }
    return '<div class="supply-lot-list">' + cached.lots.map(lot =>
      `<article class="supply-lot-card" aria-label="Lot ${escAttr(lot.lot_code || '')}">` +
        renderSupplyFieldList([
          ['Lot code', `<span class="supply-lot-code">${escHtml(lot.lot_code || '\u2014')}</span>`],
          ['Lot date', escHtml(formatSupplyLotDate(lot.lot_date))],
          ['Remaining quantity', `<span class="supply-lot-remaining">${fmtWt(lot.remaining)} ${escHtml(lot.unit || product.unit || '')}</span>`, 'supply-detail-field-quantity'],
        ]) +
      '</article>'
    ).join('') + '</div>';
  }

  async function loadSupplyLots(productId) {
    if (state.supplies.lotCache[productId]) return;
    state.supplies.lotCache[productId] = { status: 'loading', lots: [] };
    renderSuppliesInventory();
    try {
      const data = await fetchSalesAPI(`/supplies/inventory/${productId}/lots`);
      state.supplies.lotCache[productId] = {
        status: 'loaded',
        lots: sortSupplyLots(data.lots || []),
      };
    } catch (e) {
      state.supplies.lotCache[productId] = {
        status: 'error',
        message: supplyApiErrorMessage(e),
        lots: [],
      };
    }
    renderSuppliesInventory();
  }

  function toggleSupplyProduct(productId) {
    if (state.supplies.expandedProductIds.has(productId)) {
      state.supplies.expandedProductIds.delete(productId);
      renderSuppliesInventory();
      return;
    }
    state.supplies.expandedProductIds.add(productId);
    if (!state.supplies.lotCache[productId]) loadSupplyLots(productId);
    else renderSuppliesInventory();
  }

  function renderSuppliesInventory() {
    const container = document.getElementById('supplies-inventory-table');
    if (!state.supplies.inventoryLoaded) return;
    const query = document.getElementById('supplies-search').value.trim().toLowerCase();
    const showArchived = state.supplies.inventoryTab !== 'low' && FLArchive.showArchived('supplies');
    const canArchive = FLArchive.canArchive();
    const rows = supplyItemsForTab(undefined, showArchived).filter(item => item.name.toLowerCase().includes(query));
    if (rows.length === 0) {
      container.innerHTML = FLArchive.toolbar('supplies') + `<div class="orders-empty">${query ? 'No products match this search.' : 'No products in this category.'}</div>`;
      FLArchive.bind(container, 'supplies', renderSuppliesInventory, message => showSupplyFeedback(message, 'error'));
      return;
    }

    let html = FLArchive.toolbar('supplies') + '<div class="supplies-table-scroll"><table class="orders-table supplies-table"><thead><tr>' +
      '<th>Name</th><th class="num">On Hand</th><th>Unit</th><th class="num">Incoming</th><th>Status</th>' +
      '</tr></thead><tbody>';
    rows.forEach(item => {
      const expanded = state.supplies.expandedProductIds.has(item.product_id);
      const detailId = `supply-lots-${item.product_id}`;
      const incoming = openExpectedReceiptsForProduct(item.product_id);
      const incomingTotal = incoming.reduce((total, receipt) => total + Number(receipt.remaining || 0), 0);
      const unitIsPounds = /^(lb|lbs)$/i.test((item.unit || '').trim());
      const incomingDisplay = state.supplies.expectedReceiptsLoaded
        ? (incomingTotal > 0 ? (unitIsPounds ? fmtWt(incomingTotal) : `${fmtWt(incomingTotal)} lb`) : '\u2014')
        : (state.supplies.expectedReceiptsError ? 'Unavailable' : 'Loading...');
      const archItem = { product_id: item.product_id, name: item.name, archived: item.active === false };
      html += `<tr class="supply-item-row${item.is_low ? ' supply-item-low' : ''}${FLArchive.rowClass(archItem)}" data-product-id="${item.product_id}" tabindex="0" role="button" aria-expanded="${expanded}" aria-controls="${detailId}">`;
      html += `<td>${FLArchive.rowCheckbox('supplies', archItem, canArchive)}<span class="supply-row-caret" aria-hidden="true">&#9656;</span><span class="supply-product-name">${escHtml(item.name)}</span> ${item.category === 'ingredient' ? lotHistoryLink(item.product_id, item.name) : ''}${FLArchive.rowControls('supplies', archItem, canArchive)}</td>`;
      html += `<td class="num">${fmtWt(item.on_hand)}</td><td>${escHtml(item.unit || '')}</td><td class="num">${incomingDisplay}</td>`;
      html += `<td>${item.is_low ? '<span class="so-badge supply-low-badge">Low Stock</span>' : ''}</td></tr>`;
      if (expanded) {
        html += `<tr id="${detailId}" class="supply-lot-detail-row"><td colspan="5"><div class="supply-lot-detail">${renderSupplyExpectedReceiptDetail(item)}${renderSupplyLotDetail(item)}</div></td></tr>`;
      }
    });
    html += '</tbody></table></div>';
    container.innerHTML = html;
    FLArchive.bind(container, 'supplies', () => refreshSuppliesInventory(), message => showSupplyFeedback(message, 'error'));

    container.querySelectorAll('.supply-item-row').forEach(row => {
      const toggle = () => toggleSupplyProduct(Number(row.dataset.productId));
      row.addEventListener('click', event => { if (!event.target.closest('a,button,input')) toggle(); });
      row.addEventListener('keydown', event => {
        if (event.target !== row) return;
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          toggle();
        }
      });
    });
  }

  function formatSupplyRequestTime(value) {
    if (!value) return '\u2014';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString('en-US', {
      timeZone: 'America/New_York',
      month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit',
    }) + ' ET';
  }

  // Keep the status prefix when unwrapping a structured error: "HTTP 409: Lot
  // already allocated" says which failure class it was and stays pasteable,
  // where the bare message alone does not.
  function supplyApiErrorMessage(error) {
    const raw = (error && error.message) || '';
    const match = /^HTTP (\d+): ([\s\S]*)$/.exec(raw);
    if (!match) return raw || 'Request failed.';
    try {
      const body = JSON.parse(match[2]);
      const message = body.detail?.message || body.error_detail?.message;
      if (message) return `HTTP ${match[1]}: ${message}`;
    } catch (_) {
      // Not structured JSON — fall through to the raw message, which already
      // carries the status prefix.
    }
    return raw;
  }

  function showSupplyFeedback(message, kind = 'success') {
    const el = document.getElementById('supply-requests-feedback');
    clearTimeout(state.supplies.feedbackTimer);
    el.textContent = message;
    el.className = `supply-feedback ${kind}`;
    state.supplies.feedbackTimer = setTimeout(() => el.classList.add('hidden'), 6000);
  }

  async function refreshSupplyRequests({ headers } = {}) {
    const latest = beginLoad('supply-requests-error');
    hideError('supply-requests-error');
    const container = document.getElementById('supply-requests-list');
    if (!state.supplies.requestsLoaded) {
      container.innerHTML = '<div class="loading-indicator">Loading supply requests...</div>';
    }
    try {
      const data = await fetchSalesAPI('/supply-requests?status=all&limit=500', { headers });
      if (!latest()) return;
      // Migration 114: the list moved to Purchase requests, which only Arturo, Luz and Michael see.
      state.supplies.movedTo = typeof data.moved_to === 'string' ? data.moved_to : '';
      state.supplies.requests = (data.supply_requests || []).sort((a, b) =>
        Date.parse(b.created_at || '') - Date.parse(a.created_at || '') || Number(b.id) - Number(a.id)
      );
      state.supplies.requestsLoaded = true;
      markRefreshed('supply-requests-error');
      renderSupplyRequests();
    } catch (e) {
      if (!latest()) return;
      container.innerHTML = '';
      if (e.accessUnavailable || (window.FL && window.FL.isStall(e))) showLoadError('supply-requests-error', '', e, refreshSupplyRequests);
      else {
        showError('supply-requests-error', 'Failed to load supply requests: ' + supplyApiErrorMessage(e));
        setRefreshFailed('supply-requests-error', true);
      }
    }
  }

  function renderSupplyRequests() {
    const container = document.getElementById('supply-requests-list');
    if (!state.supplies.requestsLoaded) return;
    const openCount = state.supplies.requests.filter(request => request.status === 'open').length;
    const countBadge = document.getElementById('supply-requests-open-count');
    countBadge.textContent = String(openCount);
    countBadge.setAttribute('aria-label', `${openCount} open supply requests`);
    renderAttentionStrip();
    if (state.supplies.movedTo) {
      const box = document.createElement('div'); box.className = 'orders-empty';
      const link = document.createElement('a'); link.href = state.supplies.movedTo;
      link.textContent = (globalThis.FLLayout?.t('Supply requests are now Purchase requests','Ahora son Solicitudes de compra')??'Supply requests are now Purchase requests / Ahora son Solicitudes de compra');
      box.append(link); container.replaceChildren(box);
      return;
    }
    const showDone = document.getElementById('supply-requests-show-done').checked;
    const requests = state.supplies.requests.filter(request => showDone || request.status === 'open');
    if (requests.length === 0) {
      container.innerHTML = `<div class="orders-empty"><div class="orders-empty-icon">&#10003;</div>${showDone ? 'No supply requests yet.' : 'No open supply requests.'}</div>`;
      return;
    }
    let html = '<div class="supplies-table-scroll"><table class="orders-table supply-requests-table"><thead><tr>' +
      '<th>Item</th><th class="num">Quantity</th><th>Note</th><th>Requested By</th><th>Requested</th><th>Status</th><th></th>' +
      '</tr></thead><tbody>';
    requests.forEach(request => {
      const qty = request.qty == null ? '\u2014' : `${fmtWt(request.qty)}${request.unit ? ' ' + escHtml(request.unit) : ''}`;
      html += `<tr class="${request.status === 'done' ? 'supply-request-done' : ''}">`;
      html += `<td><div class="supply-request-name">${escHtml(request.display_name || request.item_text || 'Unnamed item')}</div>${request.sku ? `<div class="er-sku">SKU ${escHtml(request.sku)}</div>` : ''}</td>`;
      html += `<td class="num">${qty}</td><td class="supply-request-note">${escHtml(request.note || '\u2014')}</td>`;
      html += `<td>${escHtml(request.requested_by)}</td><td>${escHtml(formatSupplyRequestTime(request.created_at))}</td>`;
      html += `<td><span class="so-badge ${request.status === 'open' ? 'er-badge-open' : 'er-badge-closed'}">${request.status === 'open' ? 'Open' : 'Done'}</span></td>`;
      html += request.status === 'open'
        ? `<td class="supply-request-actions"><button type="button" class="btn-sm supply-request-done-btn" data-request-id="${request.id}">Done</button></td>`
        : '<td></td>';
      html += '</tr>';
    });
    html += '</tbody></table></div>';
    container.innerHTML = html;
    container.querySelectorAll('.supply-request-done-btn').forEach(button => {
      button.addEventListener('click', () => markSupplyRequestDone(Number(button.dataset.requestId), button));
    });
  }

  async function markSupplyRequestDone(requestId, button) {
    hideError('supply-requests-error');
    button.disabled = true;
    button.textContent = 'Saving...';
    try {
      const data = await fetchSalesAPI(`/supply-requests/${requestId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: 'done' }),
      });
      showSupplyFeedback(data.message || `Supply request #${requestId} marked done.`);
      await refreshSupplyRequests();
    } catch (e) {
      button.disabled = false;
      button.textContent = 'Done';
      showError('supply-requests-error', 'Failed to mark request done: ' + supplyApiErrorMessage(e));
    }
  }

  function updateSupplyRequestTargetFields() {
    const value = document.getElementById('supply-request-product').value;
    const unlisted = value === '__other__';
    document.getElementById('supply-request-unlisted-fields').classList.toggle('hidden', !unlisted);
    const unitEl = document.getElementById('supply-request-qty-unit');
    if (unlisted) {
      const unit = document.getElementById('supply-request-unit').value.trim();
      unitEl.textContent = unit;
    } else {
      const product = state.supplies.inventory.find(item => String(item.product_id) === value);
      unitEl.textContent = product?.request_unit || product?.unit || '';
    }
  }

  function updateSupplyRequestedByFields() {
    const other = document.getElementById('supply-request-requested-by').value === 'Other';
    document.getElementById('supply-request-other-name-group').classList.toggle('hidden', !other);
  }

  function openSupplyRequestModal() {
    if (state.supplies.movedTo) { window.location.href = state.supplies.movedTo; return; }
    state.supplies.lastFocusedElement = document.activeElement;
    const form = document.getElementById('supply-request-form');
    form.reset();
    hideError('supply-request-modal-error');
    populateSupplyProductSelector();
    updateSupplyRequestTargetFields();
    updateSupplyRequestedByFields();
    document.getElementById('supply-request-modal-overlay').classList.remove('hidden');
    document.getElementById('supply-request-product').focus();
  }

  function closeSupplyRequestModal() {
    globalThis.FLLayout?.work?.saved(document.getElementById('supply-request-modal-overlay'));
    document.getElementById('supply-request-modal-overlay').classList.add('hidden');
    if (state.supplies.lastFocusedElement?.focus) state.supplies.lastFocusedElement.focus();
  }

  async function submitSupplyRequest(event) {
    event.preventDefault();
    hideError('supply-request-modal-error');
    const target = document.getElementById('supply-request-product').value;
    if (!target) {
      showError('supply-request-modal-error', 'Select a product or choose Product not listed.');
      return;
    }
    const qtyValue = document.getElementById('supply-request-qty').value.trim();
    const qty = qtyValue === '' ? null : Number(qtyValue);
    if (qty !== null && (!Number.isFinite(qty) || qty <= 0)) {
      showError('supply-request-modal-error', 'Quantity must be greater than zero when provided.');
      return;
    }
    let requestedBy = document.getElementById('supply-request-requested-by').value;
    if (!requestedBy) {
      showError('supply-request-modal-error', 'Select who is requesting this supply.');
      return;
    }
    if (requestedBy === 'Other') {
      requestedBy = document.getElementById('supply-request-other-name').value.trim();
      if (!requestedBy) {
        showError('supply-request-modal-error', 'Enter the requester name.');
        return;
      }
    }

    const body = {
      qty,
      note: document.getElementById('supply-request-note').value.trim() || null,
      requested_by: requestedBy,
    };
    if (target === '__other__') {
      const item = document.getElementById('supply-request-item').value.trim();
      const unit = document.getElementById('supply-request-unit').value.trim();
      if (!item) {
        showError('supply-request-modal-error', 'Enter the item name.');
        return;
      }
      if (!unit) {
        showError('supply-request-modal-error', 'Enter a unit for the unlisted item.');
        return;
      }
      body.item_text = `${item} (unit: ${unit})`;
    } else {
      body.product_id = Number(target);
    }

    const button = document.getElementById('supply-request-submit-btn');
    button.disabled = true;
    button.textContent = 'Submitting...';
    try {
      const data = await fetchSalesAPI('/supply-requests', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      closeSupplyRequestModal();
      showSupplyFeedback(data.message || 'Supply request created.');
      await refreshSupplyRequests();
    } catch (e) {
      showError('supply-request-modal-error', supplyApiErrorMessage(e));
    } finally {
      button.disabled = false;
      button.textContent = 'Submit Request';
    }
  }

  function initSupplies() {
    if (globalThis.FLLayout) {
      const low = document.createElement('button');
      low.type = 'button';
      low.className = 'supplies-subtab';
      low.dataset.supplyTab = 'low';
      low.setAttribute('role', 'tab');
      low.setAttribute('aria-selected', 'false');
      low.textContent = FLLayout.t('Low stock', 'Inventario bajo');
      document.querySelector('.supplies-subtabs').append(low);
    }
    document.querySelectorAll('.supplies-subtab').forEach(button => {
      button.addEventListener('click', () => {
        state.supplies.inventoryTab = button.dataset.supplyTab;
        document.querySelectorAll('.supplies-subtab').forEach(tab => {
          const active = tab === button;
          tab.classList.toggle('active', active);
          tab.setAttribute('aria-selected', String(active));
        });
        renderSuppliesInventory();
      });
    });
    document.getElementById('supplies-search').addEventListener('input', renderSuppliesInventory);
    document.getElementById('supply-request-btn').addEventListener('click', openSupplyRequestModal);
    document.getElementById('supply-requests-refresh-btn').addEventListener('click', refreshSupplyRequests);
    document.getElementById('supply-requests-show-done').addEventListener('change', renderSupplyRequests);
    document.getElementById('supply-request-product').addEventListener('change', updateSupplyRequestTargetFields);
    document.getElementById('supply-request-unit').addEventListener('input', updateSupplyRequestTargetFields);
    document.getElementById('supply-request-requested-by').addEventListener('change', updateSupplyRequestedByFields);
    document.getElementById('supply-request-form').addEventListener('submit', submitSupplyRequest);
    document.getElementById('supply-request-modal-close').addEventListener('click', closeSupplyRequestModal);
    document.getElementById('supply-request-cancel-btn').addEventListener('click', closeSupplyRequestModal);
    document.getElementById('supply-request-modal-overlay').addEventListener('click', event => {
      if (event.target === event.currentTarget) closeSupplyRequestModal();
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !document.getElementById('supply-request-modal-overlay').classList.contains('hidden')) {
        closeSupplyRequestModal();
      }
    });
  }

  // ── System Health: score plus keyboard-accessible, actionable details ──
  const HEALTH_CHECK_HELP = {
    negative_lot_balances: ['Negative lot balances', 'Review the lot timeline for missing receipts or excess consumption.'],
    production_missing_ilc: ['Production missing ingredient usage', 'Ask the ledger administrator to review ingredient consumption for the listed transactions.'],
    ship_missing_shipment_lines: ['Shipments missing line details', 'Ask the ledger administrator to reconcile the listed shipment transactions.'],
    lots_missing_received_at: ['Lots missing received dates', 'Review receipt dates with the receiving team. This check supplies a count only; ask the ledger administrator for the affected lots.'],
    lots_missing_supplier_lot_code: ['Lots missing supplier lot codes', 'Compare the listed lots with supplier delivery documents.'],
    finished_goods_missing_case_size: ['Packed products missing case weight', 'Ask the ledger administrator to set the correct case weight for the listed products.'],
    floating_point_dust: ['Very small residual lot balances', 'Review the listed lot balances with the ledger administrator before making any correction.'],
  };

  async function refreshHealthBadge({ headers } = {}) {
    const badge = document.getElementById('health-badge');
    const body = document.getElementById('health-details');
    const retry = document.getElementById('health-retry');
    retry.disabled = true;
    try {
      const requestHeaders = new Headers(headers || {});
      requestHeaders.set('X-API-Key', await FLDashboard.key());
      const res = await FL.fetchWithTimeout(SALES_API_BASE + '/audit/integrity', { headers: requestHeaders });
      if (!res.ok) throw new Error('Failed');
      const data = await res.json();
      if (!Number.isFinite(data.score) || !Array.isArray(data.checks)) throw new Error('Incomplete health check');
      const score = data.score;
      const failures = data.checks.filter(c => c.status === 'fail');
      setHealthScore(badge, `${score}/100`);
      badge.className = 'health-badge ' + (score >= 90 ? 'health-green' : score >= 70 ? 'health-yellow' : 'health-red');
      badge.title = `${failures.length} checks need review. Open health details.`;
      badge.setAttribute('aria-label', `Health score ${score} out of 100. ${failures.length} checks need review. Open details.`);
      body.innerHTML = `<p>Health score: <strong>${score}/100</strong>. ${failures.length ? failures.length + ' checks need review.' : 'All checks passed.'}</p>` +
        failures.map(check => {
          const [label, help] = HEALTH_CHECK_HELP[check.name] || [operationalLabel(check.name), 'Ask the ledger administrator to review this check.'];
          const records = (Array.isArray(check.details) ? check.details : []).map(record => {
            const parts = [];
            if (record.lot_code) parts.push(`Lot ${record.lot_code}`);
            else if (record.lot_id != null) parts.push(`Lot ID ${record.lot_id}`);
            if (record.transaction_id != null) parts.push(`TX-${record.transaction_id}`);
            if (record.product_id != null) parts.push(`Product ID ${record.product_id}`);
            if (record.product || record.name) parts.push(record.product || record.name);
            if (record.customer) parts.push(record.customer);
            if (record.count != null) parts.push(`${record.count} affected records (record IDs not supplied)`);
            if (record.balance != null) parts.push(`Balance: ${record.balance}${record.unit ? ' ' + ledgerUnit(record.unit) : ' (unit not supplied)'}`);
            return '<li>' + escHtml(parts.join(' · ') || 'Record details not supplied') + '</li>';
          }).join('');
          return `<section><h4>${escHtml(label)} (${escHtml(operationalLabel(check.severity))})</h4><p>${escHtml(help)}</p>` +
            (records ? `<ul>${records}</ul>` : '<p>Affected record details were not supplied by this check.</p>') + '</section>';
        }).join('');
    } catch (_) {
      setHealthScore(badge, 'unavailable');
      badge.className = 'health-badge';
      badge.title = 'Open health details to retry';
      badge.setAttribute('aria-label', 'Health check unavailable. Open details to retry.');
      body.textContent = 'Health checks could not be loaded. Retry to check the ledger; no score is available.';
      return false;
    } finally {
      retry.disabled = false;
    }
  }

  function initHealthDetails() {
    const dialog = document.getElementById('health-dialog');
    document.getElementById('health-badge').addEventListener('click', () => dialog.showModal());
    document.getElementById('health-close').addEventListener('click', () => dialog.close());
    document.getElementById('health-retry').addEventListener('click', refreshHealthBadge);
  }

  // IMP-073: the badge holds a "Health" label span beside the score, so the
  // score is written into its own span rather than over the whole badge.
  function setHealthScore(badge, value) {
    const slot = badge.querySelector('.health-score');
    if (slot) slot.textContent = value;
    else badge.textContent = value;
  }

  // ── Refresh All ──
  // ── Needs Attention strip (IMP-030) ───────────────────────────────────────
  // NOTIFY-011 (Hard rule) + NAV-001. There is no notification channel in this
  // product, so app entry is the only place an attention item can be found.
  // Dispatch checks load independently; other counts use complete loaded views.
  //
  // NOTIFY-010: a badge must count unhandled items and must never be faked.
  // Each metric therefore returns a number only when the data in hand provably
  // covers the whole population; when the user has narrowed that tab's own
  // filter the metric returns null and the strip falls back to the last count
  // it could derive honestly, or to "—" if there has never been one.

  function plantToday() {
    return new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
  }

  // Overdue expected receipts. `is_overdue` is computed by the API.
  // The loaded list is complete for this purpose when it was loaded with a
  // status that includes open records, which is the default.
  function attnOverdueReceipts() {
    const scope = state.erScope;
    if (!state.erLoaded || (scope !== 'open' && scope !== 'all')) return null;
    return state.erData.filter(r => r.is_overdue && r.status === 'open').length;
  }

  // The global bucket remains accurate while list refinements change.
  function attnOverdueOrders() {
    return state.ordersCounts?.overdue ?? null;
  }

  // Independent of list filters: always count the complete fulfillment-check set.
  async function refreshDispatchAttention({ headers } = {}) {
    const latest = beginLoad('dispatchAttention');
    try {
      const data = await fetchSalesAPI('/sales/orders/fulfillment-check', { headers });
      if (!Array.isArray(data.orders) || data.orders.some(o => typeof o.dispatch_ready !== 'boolean')) {
        throw new Error('Dispatch checks missing');
      }
      // The dispatch list opened meanwhile and is newer than this answer.
      if (!latest()) return;
      state.dispatchAttention = data.orders.filter(o => !o.dispatch_ready).length;
      markRefreshed('dispatchAttention');
    } catch (_) {
      if (!latest()) return;
      state.dispatchAttention = null;
      setRefreshFailed('dispatchAttention', true);
    }
    renderAttentionStrip();
  }

  function attnDispatchBlocked() {
    return state.dispatchAttention ?? null;
  }

  // Low-stock supplies across every category, de-duplicated — the same
  // derivation as the "All" sub-tab badge.
  function attnLowStock() {
    if (!state.supplies.inventoryLoaded) return null;
    return supplyItemsForTab('all').filter(item => item.is_low).length;
  }

  function attnSupplyRequests() {
    if (!state.supplies.requestsLoaded) return null;
    return state.supplies.requests.filter(request => request.status === 'open').length;
  }

  // Open to-dos due today or already past due. refreshNotes fetches with the
  // current category filter, so the set covers every open to-do only while
  // that filter is "all" or "todo".
  function attnTodosDue() {
    const scope = state.notesScope; // what the loaded notes cover, not what was just picked
    if (!state.notesLoaded || (scope !== 'all' && scope !== 'todo')) return null;
    const today = plantToday();
    return state.notesData.filter(n =>
      n.category === 'todo' &&
      n.status !== 'done' && n.status !== 'dismissed' &&
      n.due_date && n.due_date <= today
    ).length;
  }

  // `refresh` is the key of the load each count comes from (REFRESH_ERROR_IDS).
  const ATTENTION_METRICS = [
    { key: 'erOverdue',       refresh: 'er-error',                 compute: attnOverdueReceipts, noun: 'overdue purchase order' },
    { key: 'ordersOverdue',   refresh: 'orders-error',             compute: attnOverdueOrders,   noun: 'overdue sales order' },
    { key: 'dispatchBlocked', refresh: 'dispatchAttention',        compute: attnDispatchBlocked, noun: 'order to check before shipping' },
    { key: 'lowStock',        refresh: 'supplies-inventory-error', compute: attnLowStock,        noun: 'low-stock ingredient or supply item' },
    { key: 'supplyRequests',  refresh: 'supply-requests-error',    compute: attnSupplyRequests,  noun: 'open supply request' },
    { key: 'todosDue',        refresh: 'notes-error',              compute: attnTodosDue,        noun: 'to-do due today or overdue' },
    { key: 'refreshFailures', compute: () => state.attention.failures.size, noun: 'failed background refresh' },
  ];

  function pluralise(count, noun) {
    return count === 1 ? noun : noun + 's';
  }

  // "2:14 PM" today, "Dec 16, 2:14 PM" when the number is from another day.
  function attentionTime(when, locale) {
    const day = date => date.toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
    const options = { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit', hour12: true };
    if (day(when) !== plantToday()) Object.assign(options, { month: 'short', day: 'numeric' });
    return when.toLocaleString(locale, options);
  }

  // A count whose own refresh failed keeps its last number, so it says so on
  // screen, in both languages, and drops the note at the next good refresh.
  function renderStaleNote(chip, when) {
    chip.dataset.stale = String(Boolean(when));
    const note = chip.querySelector('[data-att-stale]');
    if (!note) return '';
    note.hidden = !when;
    const en = when ? `May be out of date, as of ${attentionTime(when, 'en-US')}` : '';
    // Short on purpose: it can stand beside several counts at once (STATUS-011).
    const es = when ? `Puede no estar al día, dato: ${attentionTime(when, 'es-US')}` : '';
    note.querySelector('[data-en]').textContent = en;
    note.querySelector('[data-es]').textContent = es;
    return when ? `. ${en} / ${es}` : '';
  }

  function renderAttentionStrip() {
    const strip = document.getElementById('attention-strip');
    if (!strip) return;

    for (const metric of ATTENTION_METRICS) {
      const chip = strip.querySelector(`[data-attention="${metric.key}"]`);
      if (!chip) continue;

      let value = metric.compute();
      let stale = false;
      if (value === null || value === undefined) {
        // Fall back to the last honestly derived figure rather than a zero.
        value = Object.prototype.hasOwnProperty.call(state.attention.last, metric.key)
          ? state.attention.last[metric.key]
          : null;
        stale = value !== null;
      } else {
        state.attention.last[metric.key] = value;
      }

      const countEl = chip.querySelector('[data-att-count]');
      const stateEl = chip.querySelector('[data-att-state]');
      const label = chip.querySelector('.att-label').textContent.trim();

      const old = value !== null && state.attention.stale.has(metric.refresh);
      const staleNote = renderStaleNote(chip, old ? state.attention.asOf[metric.refresh] : null);

      if (value === null) {
        chip.dataset.state = 'unknown';
        countEl.textContent = metric.key === 'dispatchBlocked' ? 'Check' : '—';
        stateEl.textContent = metric.key === 'dispatchBlocked' ? 'Open dispatch checks to load or retry' : 'not loaded yet';
        // ACCESS-010: the chip is icon-and-number, so it states its own purpose.
        chip.setAttribute('aria-label', `${label}: count unavailable. Open the view to load or retry.`);
        chip.title = `${label} — count unavailable. Open the view to load or retry.`;
        continue;
      }

      chip.dataset.state = value > 0 ? 'attention' : 'clear';
      // The printed value is capped so it cannot outgrow its fixed grid track
      // and rewrap the label (LAYOUT-020); the exact figure stays in the
      // accessible name and the tooltip, so nothing is lost.
      countEl.textContent = value > 999 ? '999+' : String(value);
      const phrase = `${value} ${pluralise(value, metric.noun)}`;
      const suffix = staleNote || (stale ? ' (as of the last full load)' : '');
      stateEl.textContent = phrase + suffix;
      chip.setAttribute('aria-label', `${phrase}${suffix}. Open the view.`);
      chip.title = `${phrase}${suffix}`;
    }
    globalThis.FLLayout?.home.attention(ATTENTION_METRICS,state.attention);
  }

  // Each chip resolves to the view — and the filter state — in which the item
  // can actually be handled, so the count is one tap from being worked (NAV-001).
  const ATTENTION_TARGETS = {
    erOverdue() {
      activateTab('expected');
      const status = document.getElementById('er-status-filter');
      status.value = 'open';
      document.getElementById('er-text-filter').value = '';
      document.getElementById('er-overdue-only').checked = true;
      if (state.erLoaded && state.erScope === 'open') renderExpectedReceipts();
      // The change event reloads the list and moves the visible status buttons with it.
      status.dispatchEvent(new Event('change', { bubbles: true }));
      return 'tab-expected';
    },
    ordersOverdue() {
      activateTab('orders');
      clearOrdersFilters();
      selectOrdersTab('overdue');
      return 'section-orders';
    },
    dispatchBlocked() {
      activateTab('orders');
      clearOrdersFilters();
      selectOrdersTab('dispatch_review');
      return 'section-orders';
    },
    lowStock() {
      activateTab('supplies');
      document.getElementById('supplies-search').value = '';
      const tab = globalThis.FLLayout ? 'low' : 'all';
      document.querySelector('.supplies-subtab[data-supply-tab="' + tab + '"]')?.click();
      return 'section-supplies-inventory';
    },
    supplyRequests() {
      activateTab('supplies');
      const showDone = document.getElementById('supply-requests-show-done');
      if (showDone.checked) {
        showDone.checked = false;
        renderSupplyRequests();
      }
      return 'section-supply-requests';
    },
    todosDue() {
      activateTab('notes');
      const todoBtn = document.querySelector('.notes-filter-btn[data-cat="todo"]');
      if (todoBtn && state.notesFilter !== 'todo') todoBtn.click();
      return 'tab-notes';
    },
    refreshFailures() {
      // The view that resolves a failed refresh is a successful one.
      refreshAll();
      return null;
    },
  };

  function initAttentionStrip() {
    const strip = document.getElementById('attention-strip');
    if (!strip) return;
    strip.addEventListener('click', event => {
      const chip = event.target.closest('.attention-chip');
      if (!chip) return;
      // These are real links for focus and keyboard activation, but the app has
      // no URL state yet (IMP-047), so the hash must not actually navigate —
      // a hash jump would scroll the page out from under the user.
      event.preventDefault();
      const handler = ATTENTION_TARGETS[chip.dataset.attention];
      if (!handler) return;
      const sectionId = handler();
      const section = sectionId && document.getElementById(sectionId);
      if (!section) return;
      const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      section.scrollIntoView({ block: 'start', behavior: reduced ? 'auto' : 'smooth' });
    });
    renderAttentionStrip();
  }

  async function refreshAll(options = {}) {
    const run = state.refreshRun = (state.refreshRun || 0) + 1;
    const btn = document.getElementById('refresh-btn');
    btn.classList.add('loading');
    btn.textContent = globalThis.FLLayout?.t('Refreshing…','Actualizando…')||'Refreshing...';

    const ops = globalThis.FLLayout ? [refreshProductionCalendar(options), globalThis.FLLayout.stock?.load()] : [
      refreshTodayTile(options),
      refreshProductionCalendar(options),
      refreshFinishedGoods(options),
      refreshBatchInventory(options),
      refreshIngredients(options),
    ];

    if(globalThis.FLLayout)ops.push(globalThis.FLLayout.entered(fetchAPI,plantToday(),()=>run===state.refreshRun));
    // Always load activity data too (even if tab not visible) so it's ready
    ops.push(refreshShipments(options));
    ops.push(refreshReceipts(options));
    ops.push(refreshDailyEntries(options));
    ops.push(refreshNotes(options));
    ops.push(refreshOrders(options));
    ops.push(refreshExpectedReceipts(options));
    ops.push(refreshSuppliesInventory(options));
    ops.push(refreshSupplyRequests(options));
    if (state.currentTab === 'recent') ops.push(refreshRecentEntries(options));
    ops.push(refreshHealthBadge(options));
    ops.push(refreshDispatchAttention(options));

    const results = await Promise.allSettled(ops);
    await allLoadsFinished();
    if (run !== state.refreshRun) return; // a newer Refresh speaks for the page now

    // "Updated" is the time everything on the page was last good, so one failed
    // load leaves the earlier time standing.
    // Supplies can load without its incoming deliveries; that is not all of it.
    if (!state.attention.failures.size && state.supplies.expectedReceiptsLoaded && results.every(r => r.status === 'fulfilled' && r.value !== false)) {
      state.lastRefresh = new Date();
      const ts = state.lastRefresh.toLocaleString('en-US', {
        timeZone: 'America/New_York',
        hour: 'numeric', minute: '2-digit', second: '2-digit',
        hour12: true
      }) + ' ET';
      document.getElementById('last-refreshed').textContent = (globalThis.FLLayout?.t('Updated: ','Actualizado: ')||'Updated: ') + ts;
    }
    btn.classList.remove('loading');
    btn.textContent = globalThis.FLLayout?.t('Refresh','Actualizar')||'Refresh';
  }

  // ── Init ──
  function init() {
    initStickyOffsets();
    initTheme();
    globalThis.FLLayout?.stock.init({fetchSalesAPI,beginLoad,markRefreshed,setRefreshFailed,fmtPallets,bindLotLinks,busy:()=>state.loads?.['stock-overview']?.pending});
    initTabs();
    initNotes();
    initOrders();
    initExpectedReceipts();
    initSalesOrderIntake();
    initSupplies();
    globalThis.FLLayout?.home.init();
    initAttentionStrip();
    initHealthDetails();

    document.getElementById('recent-entries-refresh').addEventListener('click', refreshRecentEntries);
    window.setInterval(refreshOrdersQuietly, 120000);
    document.addEventListener('visibilitychange', () => {
      refreshOrdersQuietly();
      if (document.hidden) {
        stopRecentEntriesPolling();
      } else if (state.currentTab === 'recent') {
        refreshRecentEntries(BACKGROUND_READ);
        startRecentEntriesPolling();
      }
    });

    // Theme toggle
    document.getElementById('theme-toggle').addEventListener('click', toggleTheme);

    // Refresh button
    document.getElementById('refresh-btn').addEventListener('click', refreshAll);

    // Calendar nav
    document.getElementById('cal-prev').addEventListener('click', () => {
      state.calendarOffset--;
      refreshProductionCalendar();
    });
    document.getElementById('cal-next').addEventListener('click', () => {
      if (state.calendarOffset < 0) {
        state.calendarOffset++;
        refreshProductionCalendar();
      }
    });
    document.getElementById('cal-toggle').addEventListener('click', () => {
      state.calendarMode = state.calendarMode === 'rolling' ? 'month' : 'rolling';
      state.calendarOffset = 0;
      refreshProductionCalendar();
    });

    window.addEventListener('fl-search-select', event => openSearchRecord(event.detail));
    const params = new URLSearchParams(location.search);
    const section = params.get('section');
    if (section && document.querySelector('.tab[data-tab="' + CSS.escape(section) + '"]')) activateTab(section, BACKGROUND_READ);
    if (params.has('searchRecord')) {
      try { openSearchRecord(JSON.parse(params.get('searchRecord')), BACKGROUND_READ); } catch (_) { /* Ignore invalid incoming selections. */ }
    }

    if (setDailyEntriesScope(params)) refreshDailyEntries(BACKGROUND_READ);
    if (globalThis.FLLayout) FLLayout.showDay = target => {
      const mode = setDailyEntriesScope(target);
      if (!mode) return;
      const route = new URL(location.href);
      route.searchParams.set('day', target.get('day'));
      route.searchParams.set('mode', mode.value);
      history.replaceState({}, '', route);
      document.querySelector('[data-panel="daily-entries-list"]:not(.expanded)')?.click();
      // The same change event updates the visible mode buttons and reloads the list.
      mode.dispatchEvent(new Event('change', { bubbles: true }));
    };
    initNoteReference();
    initSupplierFilter();

    // Daily Entries controls
    document.getElementById('daily-entries-date').addEventListener('change', refreshDailyEntries);
    document.getElementById('daily-entries-mode').addEventListener('change', refreshDailyEntries);

    // Lot panel close
    document.getElementById('lot-panel-close').addEventListener('click', closeLotPanel);
    document.getElementById('lot-panel-overlay').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) closeLotPanel();
    });

    // Activity tab collapsibles (pre-rendered in HTML)
    document.querySelectorAll('.collapsible-header[data-panel]').forEach(header => {
      header.addEventListener('click', () => {
        togglePanel(header.dataset.panel);
      });
    });

    // Initial data load
    refreshAll(BACKGROUND_READ);
  }

  // Kick off
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
