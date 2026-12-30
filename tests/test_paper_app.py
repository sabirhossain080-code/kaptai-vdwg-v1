"""Checks for kaptai_vdwg_app.html. Usage: python test_paper_app.py NEW.html [ORIGINAL.html chart.umd.js]
Needs: pip install playwright; playwright install chromium. All inputs are made up; the weather service is simulated."""
import sys, json, re, datetime as dt, pathlib
from playwright.sync_api import sync_playwright
new = pathlib.Path(sys.argv[1]).resolve().as_uri()
T = dt.datetime.now(dt.timezone(dt.timedelta(hours=6))).date()
Y = T - dt.timedelta(1)
fails = 0
def check(name, ok, info=''):
    global fails
    fails += not ok
    print(('PASS ' if ok else 'FAIL ') + name, info)
N = 90
days = [Y - dt.timedelta(N - 1 - i) for i in range(N)]
stage = [round(92 - 0.09 * i, 2) for i in range(N)]
rain = [12.0 if i % 6 == 0 else 1.5 for i in range(N)]
H = 'date,dam_stage_ft,catchment_rain_mm'
rows = [f'{d},{s},{r}' for d, s, r in zip(days, stage, rain)]
def edit(i, text): return rows[:i] + [text] + rows[i + 1:]
meteo = {'mode': 'ok'}
def route(r):
    if 'api.open-meteo.com' not in r.request.url: return r.abort()
    if meteo['mode'] == 'down': return r.fulfill(status=500, body='')
    q = dict(x.split('=') for x in r.request.url.split('?')[1].split('&'))
    ds = [T + dt.timedelta(k) for k in range(-int(q['past_days']), int(q['forecast_days']))]
    pr = [3.0] * len(ds)
    if meteo['mode'] == 'gap': pr[20] = None
    r.fulfill(status=200, content_type='application/json', headers={'Access-Control-Allow-Origin': '*'},
              body=json.dumps({'daily': {'time': [str(d) for d in ds], 'precipitation_sum': pr}}))
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={'width': 1366, 'height': 950}); errs, ext = [], []
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.on('request', lambda r: ext.append(r.url) if r.url.startswith('http') else None)
    pg.route(re.compile('^https?://'), route)
    pg.goto(new); pg.wait_for_timeout(600)
    check('opens with no internet requests', not ext and not errs, errs[:1])
    J = pg.evaluate
    shown = lambda: J("()=>{const h=document.getElementById('controlsPanel').nextElementSibling.classList.contains('invisible');const l=state.lastPred.at(-1);return {hidden:h,date:l&&l.date,x:l&&l.w2_excess_ft,t:l&&l.advisory_tier,s:l&&l.dam_stage_ft,n:state.lastPred.length,first:state.lastPred[0]&&state.lastPred[0].w2_excess_ft,note:document.getElementById('inputNotice').innerText}}")
    demo = {}
    for k in J('Object.keys(APP_DATA.demo_presets)'):
        pg.select_option('#presetSelect', k); demo[k] = shown()
    print('   demo note:', demo['peak_2026_06_04']['note'])
    pg.select_option('#dataModeSelect', 'csv'); r = shown()
    check('CSV mode without a file shows no numbers', r['hidden'] and r['n'] == 0, r['note'])
    def load(rs, h=H):
        pg.set_input_files('#csvFileInput', files=[{'name': 't.csv', 'mimeType': 'text/csv', 'buffer': (h + '\n' + '\n'.join(rs)).encode()}])
        pg.wait_for_timeout(250); q = shown(); q['msg'] = pg.inner_text('#csvStatus'); return q
    base = load(rows)
    check('normal CSV', not base['hidden'] and base['n'] == 30 and base['date'] == str(Y), f"{base['x']:+.3f} ft {base['t']}")
    check('newest-first gives the same result', abs(load(rows[::-1])['x'] - base['x']) < 1e-9)
    full = J("t=>{const r=parseCsvText(t).rows;return predictOperationalSeries(r,false,[]).slice(-30)[0].w2_excess_ft}", H + '\n' + '\n'.join(rows))
    check('first charted day uses the full history', abs(base['first'] - full) < 1e-9)
    check('blank middle stage is filled and reported', 'filled' in load(edit(80, f'{days[80]},,{rain[80]}'))['note'])
    bad = {'blank last stage': edit(N-1, f'{days[-1]},,1'), 'stage in metres': [f'{d},{s*.3048:.2f},{r}' for d, s, r in zip(days, stage, rain)],
           'DD/MM/YYYY dates': [f'{d:%d/%m/%Y},{s},{r}' for d, s, r in zip(days, stage, rain)], 'blank rain': edit(85, f'{days[85]},{stage[85]},'),
           'negative rain': edit(85, f'{days[85]},{stage[85]},-2'), 'duplicate date': rows + [rows[-1]], 'missing recent date': rows[:80] + rows[81:],
           'short line': edit(85, f'{days[85]},{stage[85]}'), 'four blank stages': [f'{d},{"" if 70 <= i < 74 else s},{r}' for i, (d, s, r) in enumerate(zip(days, stage, rain))]}
    for k, v in bad.items():
        load(rows); q = load(v); check(k + ' is rejected and old numbers cleared', q['hidden'] and q['n'] == 0, q['msg'][:110])
    check('blank dam rain is rejected', load([x + (',' if i == 88 else ',2') for i, x in enumerate(rows)], H + ',dam_rain_mm')['hidden'])
    check('old date gap: earlier rows dropped and reported', 'not used' in load(rows[:20] + rows[25:])['note'])
    check('short history is reported', 'Only 20 days' in load(rows[-20:])['note'])
    check('3 ft jump is reported', 'typing error' in load(edit(60, f'{days[60]},{stage[60]+9.9:.2f},1'))['note'])
    pg.select_option('#dataModeSelect', 'live'); check('live mode before fetching shows no numbers', shown()['hidden'])
    pg.click('#fetchLiveBtn'); pg.wait_for_timeout(700); q = shown()
    check('live result is dated yesterday with the entered stage', q['date'] == str(Y) and abs(q['s'] - 86) < 1e-9 and q['n'] == 30, q['date'])
    for m in ('gap', 'down'):
        meteo['mode'] = m; pg.click('#fetchLiveBtn'); pg.wait_for_timeout(700); check(f'weather {m}: no numbers shown', shown()['hidden'], pg.inner_text('#liveStatus'))
    pg.select_option('#dataModeSelect', 'sim'); q = shown(); check('simulator works', not q['hidden'] and q['n'] == 30, q['note'])
    load_ok = J("d=>{state.useManualPass=true;document.getElementById('manPassDate').value=d;updateAll();return document.getElementById('inputNotice').innerText}", str(T + dt.timedelta(3)))
    check('future satellite pass is ignored and reported', 'not used' in load_ok)
    J('state.useManualPass=false'); pg.click('#win15Btn'); check('15-day view', shown()['n'] == 15); pg.click('#win30Btn')
    pg.select_option('#dataModeSelect', 'demo'); pg.select_option('#presetSelect', 'peak_2026_06_04'); pg.wait_for_timeout(900)
    pg.screenshot(path='paper_app.png'); check('no script errors', not errs, errs[:2])
    # Required checks: embedded model == results/trained_operational_model.json and tables == results/table_*.csv
    import csv, math
    root = pathlib.Path(sys.argv[1]).resolve().parent
    if not (root / 'results' / 'trained_operational_model.json').is_file():
        root = pathlib.Path(__file__).resolve().parents[1]
    res_dir = root / 'results'
    app_data = json.loads(J('JSON.stringify(APP_DATA)'))
    canon_model = json.loads((res_dir / 'trained_operational_model.json').read_text(encoding='utf-8'))
    check('app model equals results/trained_operational_model.json', app_data['bundle'] == canon_model)
    canon_cfg = json.loads((root / 'configs' / 'kaptai_lake.json').read_text(encoding='utf-8'))
    check('app basin_cfg equals configs/kaptai_lake.json', app_data['basin_cfg'] == canon_cfg)

    def _csv_rows(path, pred=None):
        with open(path, newline='', encoding='utf-8') as fh:
            out = list(csv.DictReader(fh))
        return [r for r in out if pred(r)] if pred else out

    def _cmp_table(app_rows, csv_rows, key_col, num_cols, tol=1e-4):
        if len(app_rows) != len(csv_rows):
            return False, f'row count {len(app_rows)} vs {len(csv_rows)}'
        by_key = {r[key_col]: r for r in csv_rows}
        max_diff = 0.0
        for ar in app_rows:
            k = ar.get(key_col)
            if k not in by_key:
                return False, f'missing key {k}'
            cr = by_key[k]
            for col in num_cols:
                av = ar.get(col)
                cs = cr.get(col, '')
                c_is_na = (cs == '' or cs.lower() == 'nan')
                if c_is_na:
                    if av is not None:
                        return False, f'{k}.{col}: expected null, got {av}'
                else:
                    if av is None:
                        return False, f'{k}.{col}: expected {cs}, got null'
                    d = abs(float(av) - float(cs))
                    max_diff = max(max_diff, d)
                    if d > tol or math.isnan(d):
                        return False, f'{k}.{col}: {av} vs {cs} (diff={d:.2e} > {tol})'
        return True, f'n_rows={len(app_rows)}, max_diff={max_diff:.2e}'

    loyo_csv = _csv_rows(res_dir / 'table_loyo_wing2_head.csv')
    ok_l, info_l = _cmp_table(app_data['bench_loyo'], loyo_csv, 'model',
                              ('rmse', 'rmse_ft', 'mae', 'r2', 'rmse_dd', 'cov90', 'cov95', 'width90_ft'))
    check('app bench_loyo equals table_loyo_wing2_head.csv', ok_l, info_l)

    alert_csv = _csv_rows(res_dir / 'table_alert_skill_and_storage.csv', lambda r: str(r['cv_mode']).startswith('LOYO'))
    ok_a, info_a = _cmp_table(app_data['bench_alert'], alert_csv, 'model',
                              ('watch_1ft_pod', 'watch_1ft_far', 'watch_1ft_csi', 'advisory_2ft_pod', 'advisory_2ft_far', 'storage_mae_dd_Mm3', 'storage_err_red_dd_pct'))
    check('app bench_alert equals table_alert_skill_and_storage.csv', ok_a, info_a)

    s1s2_csv = _csv_rows(res_dir / 'table_s1s2_assimilation_sensitivity.csv', lambda r: str(r['cv_mode']).startswith('LOYO'))
    ok_s, info_s = _cmp_table(app_data['bench_s1s2'], s1s2_csv, 'scenario',
                              ('rmse', 'rmse_ft', 'r2', 'cov90', 'cov95', 'mean_r_s1s2_sd_m'))
    check('app bench_s1s2 equals table_s1s2_assimilation_sensitivity.csv', ok_s, info_s)

    exp_n = str(int(float(loyo_csv[0]['n'])))
    dom_ns = J("()=>['s1s2LoyoN','loyoHeadN','alertLoyoN'].map(id=>document.getElementById(id).textContent.trim())")
    check('dynamic LOYO n headings match CSV n', dom_ns == [exp_n, exp_n, exp_n], f'dom={dom_ns} vs csv={exp_n}')

    # Optional comparison against an older HTML build (pass ORIGINAL.html and chart.umd.js)
    if len(sys.argv) > 3:
        o = b.new_page(); o.add_init_script(open(sys.argv[3]).read()); o.route(re.compile('^https?://'), lambda r: r.abort())
        o.goto(pathlib.Path(sys.argv[2]).resolve().as_uri()); o.wait_for_timeout(600); m = 0
        for k, v in demo.items():
            m = max(m, abs(o.evaluate("k=>{const q=APP_DATA.demo_presets[k];state.windowDays=30;return predictOperationalSeries(q.rows,false,q.sat_passes).at(-1).w2_excess_ft}", k) - v['x']))
        fn = "([r,c,s,w])=>{state.windowDays=w;const v=predictOperationalSeries(r,c,s);state.windowDays=30;return v.map(x=>[x.w2_excess_ft,x.w2_excess_lo95_ft,x.w2_excess_hi95_ft,x.subalong_grad_cm_km,x.corridor_slope_cm_km,x.storage_adj_Mm3])}"
        rr = [dict(date=str(d), dam_stage_ft=s, catchment_rain_mm=r, dam_rain_mm=r / 2) for d, s, r in zip(days, stage, rain)]
        sat = [dict(date=str(days[70]), sensor='SWOT_Raster', obs_val=1.1, n_seg_min=50)]
        for c in (False, True):
            for s in ([], sat):
                for w in (15, 30):
                    A, B = J(fn, [rr, c, s, w]), o.evaluate(fn, [rr, c, s, w])
                    m = max(m, max(abs(x - y) for a, bb in zip(A, B) for x, y in zip(a, bb)))
        check('model results identical to the original app', m < 1e-9, f'largest difference {m:.1e}')
        check('model weights identical', J('JSON.stringify(APP_DATA)') == o.evaluate('JSON.stringify(APP_DATA)'))
    b.close()
print('\nFAILED:' if fails else '\nALL PASSED', fails or '')
sys.exit(bool(fails))
