# Nursing home recommender: Streamlit prototype.
# Uses the same logic as 05_recommender_with_decline_flags.ipynb (decline flags from 04_area_decline_models.ipynb).
# Run from the repo root:  streamlit run app.py

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px  # noqa: F401 (kept for quick charts)
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
REPORT_DIR = BASE / 'Working Data' / 'Report Models'
FLAGS_FILE = REPORT_DIR / 'latest_homes_with_flags.csv'
FLAG_MODELS_FILE = REPORT_DIR / 'flag_models.csv'
INTERVALS_FILE = REPORT_DIR / 'data_collection_intervals.csv'
ZIP_FILE = BASE / 'Working Data' / 'zip_centroids.csv'
YEARLY_DIR = BASE / 'Working Data' / 'Provider Info Yearly'

AREAS = {
    'staffing': ['total_nurse_hours_per_resident_day', 'rn_hours_per_resident_day',
                 'weekend_total_nurse_hours_per_resident_day', 'weekend_rn_hours_per_resident_day'],
    'workforce': ['total_nursing_staff_turnover', 'rn_turnover'],
    'safety': ['infection_control_citations_3yr', 'number_of_fines', 'total_number_of_penalties', 'abuse_icon'],
    'quality': ['qm_rating', 'long_stay_qm_rating'],
}
AREA_LABELS = {'staffing': 'Staffing', 'workforce': 'Workforce stability',
               'safety': 'Safety', 'quality': 'Resident quality'}
MEASURE_NAMES = {
    'total_nurse_hours_per_resident_day': 'Total nurse hours per resident per day',
    'rn_hours_per_resident_day': 'RN hours per resident per day',
    'weekend_total_nurse_hours_per_resident_day': 'Weekend nurse hours per resident per day',
    'weekend_rn_hours_per_resident_day': 'Weekend RN hours per resident per day',
    'total_nursing_staff_turnover': 'Nursing staff turnover (%)',
    'rn_turnover': 'RN turnover (%)',
    'infection_control_citations_3yr': 'Infection control citations (3 years)',
    'number_of_fines': 'Fines (3 years)',
    'total_number_of_penalties': 'Penalties (3 years)',
    'abuse_icon': 'Abuse icon (1 = flagged)',
    'qm_rating': 'Quality measure rating (1–5)',
    'long_stay_qm_rating': 'Long-stay quality rating (1–5)',
}
MEASURES = [m for ms in AREAS.values() for m in ms]
# +1 = higher is better, -1 = lower is better
DIRECTION = {m: (-1 if a in ('workforce', 'safety') else 1) for a, ms in AREAS.items() for m in ms}
MIN_NEARBY = 5
PAGE_SIZE = 10
MAP_HEIGHT = 480


# ---------- Data ----------

@st.cache_data(show_spinner='Loading CMS data...')
def load_data():
    for path in (FLAGS_FILE, FLAG_MODELS_FILE, INTERVALS_FILE):
        if not path.is_file():
            raise FileNotFoundError(f'{path} is missing. Run 04_area_decline_models.ipynb first.')
    homes = pd.read_csv(FLAGS_FILE, dtype={'ccn': str, 'zip_code': str})
    latest_period = homes['snapshot_period'].iloc[0]
    release_date = homes['release_date'].iloc[0]
    for a in AREAS:
        homes[f'flag_{a}'] = homes[f'flag_{a}'].astype(bool)

    # Coordinates from the Notebook 01 yearly file (Notebook 02 does not keep them).
    yearly = pd.read_csv(YEARLY_DIR / f'{latest_period[:4]}_provider_info_monthly_combined.csv', dtype=str,
                         encoding='utf-8-sig', usecols=['federal_provider_number', 'snapshot_period', 'Latitude', 'Longitude'])
    coords = yearly[yearly['snapshot_period'].eq(latest_period)].rename(
        columns={'federal_provider_number': 'ccn', 'Latitude': 'lat', 'Longitude': 'lon'})
    coords['ccn'] = coords['ccn'].str.strip()
    homes = homes.merge(coords[['ccn', 'lat', 'lon']].astype({'lat': float, 'lon': float}), on='ccn', how='left')
    homes = homes.dropna(subset=['lat', 'lon']).reset_index(drop=True)
    homes['zip5'] = homes['zip_code'].str.strip().str[:5].str.zfill(5)

    flag_models = pd.read_csv(FLAG_MODELS_FILE)
    intervals = pd.read_csv(INTERVALS_FILE, parse_dates=['period_start', 'period_end'])
    covers = (intervals[intervals['release_date'].eq(release_date)]
              .groupby('source', sort=False).agg(period_start=('period_start', 'min'), period_end=('period_end', 'max'))
              .reset_index())
    return homes, latest_period, release_date, flag_models, covers


def flag_notes(flag_models):
    notes = {}
    for _, r in flag_models.iterrows():
        notes[r.area] = (f'flagged homes were {r.test_lift:.1f}x as likely to decline '
                         f'(caught {100 * r.test_recall:.0f}% of declines in the 2025 test year)')
        if not r.flag_beats_baseline3:
            notes[r.area] += "; mostly reflects the home's own recent trend"
    return notes


# ---------- Logic (same as Notebook 05) ----------

def miles_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def zoom_for_radius(lat, radius_miles, height_px):
    # Map zoom at which the search circle (2 x radius) fills about 85% of the map height.
    # Web maps use 512-px tiles here: metres per pixel = 40,075,017 * cos(lat) / (512 * 2^zoom).
    metres_needed = 2 * radius_miles * 1609.34
    usable_px = 0.85 * height_px
    return float(np.log2(40075017 * np.cos(np.radians(lat)) * usable_px / (512 * metres_needed)))


def radius_circle(lat, lon, radius_miles, points=120):
    # Points on a circle of `radius_miles` around (lat, lon), for drawing the search area.
    angle = np.linspace(0, 2 * np.pi, points)
    dlat = radius_miles / 69.0 * np.sin(angle)
    dlon = radius_miles / (69.0 * np.cos(np.radians(lat))) * np.cos(angle)
    return lat + dlat, lon + dlon


@st.cache_data
def load_zip_centroids():
    # Census ZIP Code Tabulation Area centre points (Working Data/zip_centroids.csv).
    if not ZIP_FILE.is_file():
        return {}
    zips = pd.read_csv(ZIP_FILE, dtype={'zip5': str})
    return dict(zip(zips['zip5'], zip(zips['lat'], zips['lon'])))


def search_centre(homes, zip_code):
    # 1) the ZIP's own centre point from the Census file; 2) else the average location of homes
    # in that ZIP; 3) else homes sharing the first 3 digits.
    centroids = load_zip_centroids()
    if zip_code in centroids:
        return centroids[zip_code]
    in_zip = homes[homes['zip5'].eq(zip_code)]
    if in_zip.empty:
        in_zip = homes[homes['zip5'].str[:3].eq(zip_code[:3])]
    if in_zip.empty:
        return None
    return in_zip['lat'].mean(), in_zip['lon'].mean()


def score_nearby(near, weights, decline_penalty=0.0):
    near = near.copy()
    for area, ms in AREAS.items():
        pcts = [((DIRECTION[m] * near[m]).rank(pct=True) * 100).fillna(50) for m in ms]
        near[f'score_{area}'] = pd.concat(pcts, axis=1).mean(axis=1).round(1)
    total = sum(weights.values())
    near['priority_score'] = sum(weights[a] * near[f'score_{a}'] for a in AREAS) / total
    # Optional penalty: lose up to `decline_penalty` x 100 points, in proportion to how much the
    # family cares about the flagged areas.
    flagged_weight = sum(near[f'flag_{a}'] * weights[a] / total for a in AREAS)
    near['final_score'] = (near['priority_score'] - decline_penalty * 100 * flagged_weight).round(1)
    near['decline_flags'] = near.apply(lambda r: ', '.join(AREA_LABELS[a] for a in AREAS if r[f'flag_{a}']) or '—',
                                       axis=1)
    near = near.sort_values(['final_score', 'overall_rating', 'miles'], ascending=[False, False, True])
    near['rank'] = np.arange(1, len(near) + 1)
    return near


def explanation_table(home, near):
    rows = []
    for area, ms in AREAS.items():
        for m in ms:
            others = near.loc[near['ccn'] != home['ccn'], m].dropna()
            value = home[m]
            rows.append({
                'Area': AREA_LABELS[area], 'Measure': MEASURE_NAMES[m],
                'This home': 'Not reported' if pd.isna(value) else f'{round(value, 2):g}',
                'Nearby median': f'{round(others.median(), 2):g}' if len(others) else '—',
                'Better than': '—' if pd.isna(value) else f'{(DIRECTION[m] * others < DIRECTION[m] * value).mean() * 100:.0f}%',
                'Same as': '—' if pd.isna(value) else f'{(others == value).mean() * 100:.0f}%',
            })
    return pd.DataFrame(rows)


# ---------- Page settings ----------

# Weight presets (same profiles as Notebook 05). Only the ratios matter.
PRESETS = {
    'Balanced': {'staffing': 1, 'workforce': 1, 'safety': 1, 'quality': 1},
    'Staffing first': {'staffing': 4, 'workforce': 2, 'safety': 1, 'quality': 1},
    'Safety & quality first': {'staffing': 1, 'workforce': 1, 'safety': 3, 'quality': 3},
}
SHORT = {'staffing': 'Staffing', 'workforce': 'Workforce', 'safety': 'Safety', 'quality': 'Quality'}

# Questions a family can ask on a visit when an area is flagged.
QUESTIONS = {
    'staffing': ['How have your nurse and RN staffing levels changed in the last six months?',
                 'How often do you rely on agency or temporary staff?'],
    'workforce': ['How many nurses and aides have left in the past year?',
                  'Would my family member have the same regular caregivers?'],
    'safety': ['Have you had any recent inspection citations, fines or penalties? What changed afterwards?',
               'How do you handle infection control and report incidents?'],
    'quality': ['How do you prevent falls, pressure ulcers and hospital readmissions?',
                'Have any of your quality measures got worse recently? Why?'],
}

# One meaning per colour across the app (the Streamlit widgets get the same colours from .streamlit/config.toml):
#   navy  = interaction and selection (widgets, selected table row, selected home on the map)
#   slate = a score (table bars, unflagged areas on the home card)
#   blue / amber / red = a home with no / 1 / 2+ decline flags: the map dot, and that home's flagged area bars
#   on the card use the same colour, so the card matches the dot you clicked
SELECT_COLOUR = '#14213D'
SCORE_COLOUR = '#6b7a90'
FLAG_GROUPS = {'No flags': '#2a78d6', '1 flag': '#e8a200', '2+ flags': '#d03b3b'}
HOVER = dict(bgcolor='white', bordercolor=SCORE_COLOUR, font=dict(color='#1F2A44', size=13))
OTHER_HOME = '#5f5e5a'   # dark grey, drawn on a white halo so it stands out from the light map
PENALTY_LEVELS = {'Off': 0.0, 'Some': 0.25, 'Strong': 0.5}   # share of 100 points a home flagged everywhere loses
MATCH_HELP = ('Average of how this home ranks against nearby homes on the areas you care about '
              '(100 = best nearby on everything, 50 = middle). It is not a CMS rating.')


def flag_group(n):
    return 'No flags' if n == 0 else ('1 flag' if n == 1 else '2+ flags')


def flag_text(row):
    flags = [SHORT[a] for a in AREAS if row[f'flag_{a}']]
    return '⚠ ' + ', '.join(flags) if flags else '—'


def area_chart(home):
    # Four score bars (one per area) against the nearby middle (50). Flagged areas take the home's flag-category
    # colour (amber = 1 flag, red = 2+ flags, as on the map) plus a "⚠ decline flag" label; the rest stay slate.
    areas = list(AREAS)[::-1]
    scores = [home[f'score_{a}'] for a in areas]
    flagged = [bool(home[f'flag_{a}']) for a in areas]
    flag_colour = FLAG_GROUPS[flag_group(sum(flagged))]
    fig = go.Figure(go.Bar(
        x=scores, y=[AREA_LABELS[a] for a in areas], orientation='h',
        marker=dict(color=[flag_colour if f else SCORE_COLOUR for f in flagged], cornerradius=4),
        text=[f'{s:.0f}' + ('  ⚠ decline flag' if f else '') for s, f in zip(scores, flagged)],
        textposition='outside', cliponaxis=False, hoverinfo='skip'))
    fig.add_vline(x=50, line_dash='dash', line_color='#898781')
    fig.add_annotation(x=50, y=1.0, yref='paper', yanchor='bottom', text='nearby middle', showarrow=False,
                       font=dict(size=12, color='#52514e'))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=28, b=10), plot_bgcolor='rgba(0,0,0,0)',
                      xaxis=dict(range=[0, 130], tickvals=[0, 25, 50, 75, 100], gridcolor='#e1e0d9',
                                 title=dict(text='Area score (0 = worst nearby, 100 = best nearby)',
                                            font=dict(size=12, color='#52514e')),
                                 automargin=True),
                      yaxis=dict(title='', automargin=True, tickfont=dict(size=14)), showlegend=False, bargap=0.35)
    return fig


# ---------- Page ----------

st.set_page_config(page_title='Nursing Home Finder', layout='wide')
homes, latest_period, release_date, flag_models, covers = load_data()
FLAG_NOTE = flag_notes(flag_models)

st.title('Compare nursing homes near you')
st.caption(f'CMS Provider Information, release {release_date} ({latest_period}). '
           'This is a student prototype, not medical advice.')

with st.expander('What period does this data describe? (CMS publishes with a delay)'):
    for _, r in covers.iterrows():
        st.markdown(f'- **{r.source}:** {r.period_start:%b %Y} to {r.period_end:%b %Y}')
    st.caption('Read these as the recent past, not today. The decline flags predict what the next CMS releases '
               'will show, so part of a flagged decline may already have happened.')

with st.sidebar:
    st.header('Your search')
    zip_code = st.text_input('ZIP code', value='48104', max_chars=5).strip()
    radius = st.slider('Search radius (miles)', 5, 100, 25, step=5)

    st.header('What matters most to you?')
    choice = st.radio('Priorities', list(PRESETS) + ['Custom'], label_visibility='collapsed')
    if choice == 'Custom':
        st.caption('Set how important each area is. Only the relative sizes matter.')
        weights = {area: st.slider(AREA_LABELS[area], 0, 10, 5) for area in AREAS}
    else:
        weights = PRESETS[choice]
        st.caption(' · '.join(f'{SHORT[a]} ×{w}' for a, w in weights.items()))

    st.header('Predicted decline')
    st.caption('A flag marks a home in the riskiest 20% nationally for a decline in that area in the next CMS '
               'releases. Flags are always shown; the penalty lets them lower the match score.')
    penalty_choice = st.radio('Push flagged homes down the list?', list(PENALTY_LEVELS), horizontal=True,
                              help='Off = flags are only shown. Some / Strong = flagged homes lose points, more for '
                                   'flags in the areas you care about most.')
    decline_penalty = PENALTY_LEVELS[penalty_choice]
    hide_flagged = st.checkbox('Hide homes with 2 or more flags', value=False)

if not (zip_code.isdigit() and len(zip_code) == 5):
    st.info('Enter a 5-digit ZIP code to start.')
    st.stop()
if sum(weights.values()) == 0:
    st.warning('Give at least one area a weight above 0.')
    st.stop()

centre = search_centre(homes, zip_code)
if centre is None:
    st.error(f'No nursing homes found near ZIP {zip_code}.')
    st.stop()

near = homes.copy()
near['miles'] = miles_between(centre[0], centre[1], near['lat'], near['lon']).round(1)
near = near[near['miles'] <= radius]
if len(near) < MIN_NEARBY:
    st.warning(f'Only {len(near)} homes within {radius} miles. Try a larger radius.')
    if near.empty:
        st.stop()

# Scores are computed against all nearby homes; hiding only filters the list afterwards.
ranked = score_nearby(near, weights, decline_penalty)
ranked['n_flags'] = ranked[[f'flag_{a}' for a in AREAS]].sum(axis=1)
ranked['flag_group'] = ranked['n_flags'].map(flag_group)
ranked['flags_short'] = ranked.apply(flag_text, axis=1)
shown = ranked[ranked['n_flags'] < 2] if hide_flagged else ranked

# Pagination: back to page 1 (and no selected home) whenever the search or the ranking changes.
n_pages = max(1, int(np.ceil(len(shown) / PAGE_SIZE)))
search_key = (zip_code, radius, tuple(weights.values()), decline_penalty, hide_flagged)
if st.session_state.get('search_key') != search_key:
    st.session_state['search_key'] = search_key
    st.session_state['page'] = 1
    st.session_state['selected'] = None
page = min(st.session_state.get('page', 1), n_pages)
top = shown.iloc[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]

c1, c2, c3, c4 = st.columns(4)
c1.metric('Homes in search area', len(ranked))
c2.metric('Median CMS overall rating nearby', f"{ranked['overall_rating'].median():.0f}★")
c3.metric('Homes with no decline flags', int((ranked['n_flags'] == 0).sum()))
c4.metric('Homes with 2+ decline flags', int((ranked['n_flags'] >= 2).sum()))

# ----- Results: list or map view (same page of homes), with the selected home's card beside it -----
st.subheader('Homes ranked for your priorities')
view = st.segmented_control('View', ['List', 'Map'], default='List', key='view', label_visibility='collapsed')
view = view or 'List'   # clicking the selected option again clears it; fall back to the list
st.caption(f'Showing {len(top)} of {len(shown)} homes · page {page} of {n_pages} · '
           + ('click a row to see its details below.' if view == 'List'
              else 'click a numbered dot to see its details below.'))


def go_to(new_page):
    st.session_state['page'] = new_page
    st.session_state['selected'] = None


results = st.container()   # full width; the selected home's details go underneath
with results:
    if view == 'List':
        # Only the essentials; area scores and stars are in the details underneath.
        table = top[['rank', 'facility_name', 'city', 'miles', 'final_score', 'flags_short']]
        event_table = st.dataframe(
            table, hide_index=True, width='stretch', height=(len(table) + 1) * 35 + 3,
            on_select='rerun', selection_mode='single-row', key=f'table_{page}_{hash(search_key)}',
            column_config={
                'rank': st.column_config.NumberColumn('#', width='small'),
                'facility_name': st.column_config.TextColumn('Home', width='large'),
                'city': st.column_config.TextColumn('City', width='medium'),
                'miles': st.column_config.NumberColumn('Miles', format='%.1f', width='small'),
                'final_score': st.column_config.ProgressColumn('Match score', min_value=0, max_value=100,
                                                               format='%.0f', help=MATCH_HELP, color=SCORE_COLOUR),
                'flags_short': st.column_config.TextColumn(
                    'Decline flags', width='medium',
                    help='Areas where the home is in the riskiest 20% nationally for a decline in the next CMS '
                         'releases. Open the home to see what to ask about each one.'),
            })
        table_rows = tuple(event_table.selection.rows) if event_table else ()
        if table_rows and table_rows != st.session_state.get('last_table'):
            st.session_state['selected'] = top.iloc[table_rows[0]]['ccn']
        st.session_state['last_table'] = table_rows
    else:
        # The map is drawn once the selected home is known (below), so its ring can be added; read the last click now.
        map_slot = st.empty()
        map_state = st.session_state.get(f'map_{page}_{hash(search_key)}')
        try:
            points = tuple(p.get('customdata') for p in map_state['selection']['points']) if map_state else ()
        except (KeyError, TypeError):
            points = ()
        if points and points != st.session_state.get('last_map'):
            st.session_state['selected'] = points[0]
        st.session_state['last_map'] = points

    prev_col, page_col, next_col = st.columns([1, 2, 1])
    prev_col.button('← Previous', on_click=go_to, args=(page - 1,), disabled=page <= 1, width='stretch')
    page_col.markdown(f"<p style='text-align:center'>Page {page} of {n_pages}</p>", unsafe_allow_html=True)
    next_col.button('Next →', on_click=go_to, args=(page + 1,), disabled=page >= n_pages, width='stretch')

selected = st.session_state.get('selected')
if selected not in set(shown['ccn']):
    selected = top['ccn'].iloc[0]
home = shown[shown['ccn'].eq(selected)].iloc[0]

if view == 'Map':
    # Homes on this page numbered and coloured by flags; other nearby homes in grey; selected home ringed in navy.
    fig = go.Figure()
    fig.add_trace(go.Scattermap(lat=[home['lat']], lon=[home['lon']], mode='markers', name='Selected home',
                                marker=dict(size=30, color=SELECT_COLOUR, opacity=0.85), hoverinfo='skip'))
    ring_lat, ring_lon = radius_circle(centre[0], centre[1], radius)
    fig.add_trace(go.Scattermap(lat=ring_lat, lon=ring_lon, mode='lines', line=dict(color='#52514e', width=2),
                                hoverinfo='skip', showlegend=False))
    others = shown[~shown['ccn'].isin(top['ccn'])]
    # Map markers can't have outlines, so a slightly bigger white dot underneath acts as a halo.
    fig.add_trace(go.Scattermap(lat=others['lat'], lon=others['lon'], mode='markers', marker=dict(size=13, color='white'),
                                hoverinfo='skip', showlegend=False))
    fig.add_trace(go.Scattermap(lat=others['lat'], lon=others['lon'], mode='markers', name='Other nearby homes',
                                marker=dict(size=9, color=OTHER_HOME), customdata=others['ccn'],
                                text=others['facility_name'], hovertemplate='%{text}<extra>other page</extra>'))
    for group, colour in FLAG_GROUPS.items():
        part = top[top['flag_group'].eq(group)]
        if part.empty:
            continue
        fig.add_trace(go.Scattermap(
            lat=part['lat'], lon=part['lon'], mode='markers+text', name=f'This page: {group.lower()}',
            marker=dict(size=18, color=colour), text=part['rank'].astype(str), textposition='middle center',
            textfont=dict(color='white', size=11), customdata=part['ccn'],
            hovertext=part['facility_name'] + ' · ' + part['city'] + ' · ' + part['flags_short'],
            hovertemplate='#%{text} %{hovertext}<extra></extra>'))
    fig.update_layout(height=MAP_HEIGHT, margin=dict(l=0, r=0, t=10, b=0), hoverlabel=HOVER,
                      map=dict(style='carto-positron', center=dict(lat=centre[0], lon=centre[1]),
                               zoom=zoom_for_radius(centre[0], radius, MAP_HEIGHT)),
                      legend=dict(orientation='h', y=-0.02, yanchor='top', x=0))
    map_slot.plotly_chart(fig, width='stretch', on_select='rerun', selection_mode='points',
                          key=f'map_{page}_{hash(search_key)}')

# ----- Details of the selected home, underneath the list / map -----
st.divider()
flags = [a for a in AREAS if home[f'flag_{a}']]
area_scores = {a: home[f'score_{a}'] for a in AREAS}
best_area = max(area_scores, key=area_scores.get)
worst_area = min(area_scores, key=area_scores.get)
st.subheader(f"Details: #{home['rank']} {home['facility_name']}")
st.caption(f"{home['provider_address']}, {home['city']}, {home['state']} {home['zip5']} · {home['miles']} miles · "
           f"{home['certified_beds']:.0f} beds · {home['ownership_type']} · "
           + ('click another row above to see a different home.' if view == 'List'
              else 'click another numbered dot above to see a different home.'))
detail_left, detail_right = st.columns([1, 1], gap='large')
with detail_left:
    m1, m2, m3 = st.columns(3)
    m1.metric('Match score', f"{home['final_score']:.0f}", help=MATCH_HELP)
    m2.metric('CMS stars', f"{home['overall_rating']:.0f}★")
    m3.metric('Decline flags', len(flags))
    st.plotly_chart(area_chart(home), width='stretch', config={'displayModeBar': False})
    st.markdown(f"Strongest nearby on **{AREA_LABELS[best_area].lower()}**; weakest on "
                f"**{AREA_LABELS[worst_area].lower()}**.")
with detail_right:
    if flags:
        names = ', '.join(AREA_LABELS[a].lower() for a in flags)
        lifts = flag_models.set_index('area').loc[flags, 'test_lift']
        lift_text = (f'{lifts.min():.1f}' if round(lifts.min(), 1) == round(lifts.max(), 1)
                     else f'{lifts.min():.1f}–{lifts.max():.1f}')
        lines = [f'**Possible decline in {names}.** Homes flagged like this were about '
                 f'{lift_text}× as likely as a typical home '
                 'to show a decline in the next CMS reports. Most flagged homes still do not decline, so treat this '
                 'as a reason to ask, not to rule the home out.', '', '**Questions to ask on a visit**']
        for a in flags:
            lines.append(f'- *{AREA_LABELS[a]}:* ' + ' '.join(QUESTIONS[a]))
        lines[0] = '⚠ ' + lines[0]
        with st.container(border=True):   # plain box: the map's flag colours only describe whole homes
            st.markdown('\n'.join(lines))
    else:
        st.info('No decline flags: this home is not among the riskiest 20% in any area.')  # blue = no flags
    missing = [AREA_LABELS[a].lower() for a, ms in AREAS.items() if any(pd.isna(home[m]) for m in ms)]
    if missing:
        st.caption(f"Some {', '.join(missing)} measures are not reported for this home; they count as average (50).")
    with st.expander('All 12 measures for this home'):
        st.dataframe(explanation_table(home, ranked), hide_index=True, width='stretch')

with st.expander('How reliable are the decline flags?'):
    rel = flag_models.assign(area=flag_models['area'].map(AREA_LABELS))[
        ['area', 'model', 'test_lift', 'test_precision', 'test_recall', 'flag_beats_baseline3']].rename(columns={
        'area': 'Area', 'model': 'Model', 'test_lift': 'Lift', 'test_precision': 'Precision',
        'test_recall': 'Recall', 'flag_beats_baseline3': "Beats the home's own trend"})
    st.dataframe(rel.round(2), hide_index=True, width='stretch')
    st.markdown(
        '- **Lift** = how many times more likely a flagged home was to decline in the 2025 test year than a random home.\n'
        '- A decline is a drop in staffing hours, a rise in turnover, a new penalty / infection citation / abuse flag, '
        'or a quality star lost, reported in the CMS release 6 months later.\n'
        '- Flags are modest signals: most flagged homes do **not** decline. Use them as a reason to ask questions, '
        'not to rule a home out.\n'
        '- Models and thresholds: see 04_area_decline_models.ipynb.'
    )

with st.expander('How the scores work'):
    st.markdown(
        '- Each measure is ranked against the homes in your search area (0 = worst nearby, 100 = best nearby).\n'
        '- Lower is better for turnover, citations, fines, penalties and the abuse icon; higher is better for '
        'staffing and quality ratings.\n'
        '- A missing measure counts as the nearby middle (50), so homes are neither rewarded nor punished for missing data.\n'
        '- Each area score is the average of its measures. The match score is the weighted average of the four areas, '
        'minus the decline penalty if you turned it on.\n'
        '- Ties are broken by CMS overall rating, then distance.\n'
        '- Scores are relative: the same home can score differently in a different search area.'
    )
