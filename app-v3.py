# Nursing home recommender: Streamlit prototype.
# Run from the repository root: streamlit run app-v3.py
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
REPORT_DIR = BASE / 'Working Data' / 'Report Models'
YEARLY_DIR = BASE / 'Working Data' / 'Provider Info Yearly'
ZIP_FILE = BASE / 'Working Data' / 'zip_centroids.csv'
AREAS = {
    'staffing': ['total_nurse_hours_per_resident_day', 'rn_hours_per_resident_day', 'weekend_total_nurse_hours_per_resident_day', 'weekend_rn_hours_per_resident_day'],
    'workforce': ['total_nursing_staff_turnover', 'rn_turnover'],
    'safety': ['infection_control_citations_3yr', 'number_of_fines', 'total_number_of_penalties', 'abuse_icon'],
    'quality': ['qm_rating', 'long_stay_qm_rating'],
}
AREA_LABELS = {'staffing': 'Staffing', 'workforce': 'Workforce stability', 'safety': 'Safety', 'quality': 'Resident quality'}
MEASURES = [m for ms in AREAS.values() for m in ms]
MEASURE_NAMES = dict(zip(MEASURES, ['Total nurse hours per resident per day', 'RN hours per resident per day', 'Weekend nurse hours per resident per day', 'Weekend RN hours per resident per day', 'Nursing staff turnover (%)', 'RN turnover (%)', 'Infection control citations (3 years)', 'Fines (3 years)', 'Penalties (3 years)', 'Abuse icon (1 = flagged)', 'Quality measure rating (1–5)', 'Long-stay quality rating (1–5)']))
DIRECTION = {m: (-1 if a in ('workforce', 'safety') else 1) for a, ms in AREAS.items() for m in ms}
MIN_NEARBY, PAGE_SIZE, MAP_HEIGHT = 5, 5, 620
PRESETS = {'Balanced': dict(zip(AREAS, [1,1,1,1])), 'Staffing first': dict(zip(AREAS, [4,2,1,1])), 'Safety & quality first': dict(zip(AREAS, [1,1,3,3]))}
SHORT = dict(zip(AREAS, ['Staffing','Workforce','Safety','Quality']))
QUESTIONS = {
    'staffing': ['How have your nurse and RN staffing levels changed in the last six months?', 'How often do you rely on agency or temporary staff?'],
    'workforce': ['How many nurses and aides have left in the past year?', 'Would my family member have the same regular caregivers?'],
    'safety': ['Have you had any recent inspection citations, fines or penalties? What changed afterwards?', 'How do you handle infection control and report incidents?'],
    'quality': ['How do you prevent falls, pressure ulcers and hospital readmissions?', 'Have any of your quality measures got worse recently? Why?'],
}
SELECT_COLOUR, SCORE_COLOUR, OTHER_HOME = '#174F50', '#367D78', '#5f5e5a'
FLAG_GROUPS = {'No flags': '#2a78d6', '1 flag': '#e8a200', '2+ flags': '#d03b3b'}
PENALTY_LEVELS = {'Off': 0.0, 'Some': 0.25, 'Strong': 0.5}
MATCH_HELP = 'Average of how this home ranks against nearby homes on the areas you care about, minus any selected decline penalty. It is not a CMS rating.'


def csv_path(path):
    for candidate in (path.with_suffix(path.suffix + '.gz'), path):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Missing {path}. Run the preceding notebooks first.')


def parse_flags(series):
    values = series.astype(str).str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False, '1.0': True, '0.0': False})
    if values.isna().any():
        raise ValueError(f'Invalid or missing flag values in {series.name}. Check Notebook 04 outputs.')
    return values.astype(bool)


@st.cache_data(show_spinner='Loading CMS data...')
def load_data():
    homes = pd.read_csv(csv_path(REPORT_DIR / 'latest_homes_with_flags.csv'), dtype={'ccn': str, 'zip_code': str})
    if homes.empty:
        raise ValueError('The latest homes file is empty.')
    latest_period = str(homes['snapshot_period'].iloc[0])
    release_date = str(homes['release_date'].iloc[0])
    for a in AREAS:
        homes[f'flag_{a}'] = parse_flags(homes[f'flag_{a}'])
    yearly = csv_path(YEARLY_DIR / f'{latest_period[:4]}_provider_info_monthly_combined.csv')
    cols = ['federal_provider_number', 'snapshot_period', 'Latitude', 'Longitude']
    parts = []
    for chunk in pd.read_csv(yearly, dtype=str, encoding='utf-8-sig', usecols=cols, chunksize=50000):
        parts.append(chunk.loc[chunk['snapshot_period'].eq(latest_period)].copy())
    coords = pd.concat(parts, ignore_index=True).rename(columns={'federal_provider_number': 'ccn', 'Latitude': 'lat', 'Longitude': 'lon'})
    del parts
    homes['ccn'] = homes['ccn'].str.strip()
    coords['ccn'] = coords['ccn'].str.strip()
    for col in ['lat', 'lon']:
        coords[col] = pd.to_numeric(coords[col], errors='coerce')
    coords = coords[['ccn','lat','lon']].dropna().drop_duplicates()
    homes = homes.merge(coords, on='ccn', how='left', validate='one_to_one').dropna(subset=['lat','lon']).reset_index(drop=True)
    if homes.empty:
        raise ValueError('No matching facility coordinates found for the latest release.')
    homes['zip5'] = homes['zip_code'].str.strip().str[:5].str.zfill(5)
    flag_models = pd.read_csv(csv_path(REPORT_DIR / 'flag_models.csv'))
    flag_models['flag_beats_baseline3'] = parse_flags(flag_models['flag_beats_baseline3'])
    intervals = pd.read_csv(csv_path(REPORT_DIR / 'data_collection_intervals.csv'), parse_dates=['period_start','period_end'])
    covers = intervals.loc[intervals['release_date'].astype(str).eq(release_date)].groupby('source', sort=False).agg(period_start=('period_start','min'), period_end=('period_end','max')).reset_index()
    return homes, latest_period, release_date, flag_models, covers


@st.cache_data
def load_zip_centroids():
    try:
        zips = pd.read_csv(csv_path(ZIP_FILE), dtype={'zip5': str})
    except FileNotFoundError:
        return {}
    return dict(zip(zips['zip5'], zip(zips['lat'], zips['lon'])))


def search_centre(homes, zip_code):
    centroids = load_zip_centroids()
    if zip_code in centroids:
        return centroids[zip_code]
    in_zip = homes[homes['zip5'].eq(zip_code)]
    if in_zip.empty:
        in_zip = homes[homes['zip5'].str[:3].eq(zip_code[:3])]
    return None if in_zip.empty else (in_zip['lat'].mean(), in_zip['lon'].mean())


def miles_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 3958.8 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def zoom_for_radius(lat, radius, height):
    return float(np.log2(40075017*np.cos(np.radians(lat))*0.85*height/(512*2*radius*1609.34)))


def radius_circle(lat, lon, radius, points=120):
    angle = np.linspace(0, 2*np.pi, points)
    return lat + radius/69*np.sin(angle), lon + radius/(69*np.cos(np.radians(lat)))*np.cos(angle)


def score_nearby(near, weights, decline_penalty=0):
    near = near.copy()
    for area, ms in AREAS.items():
        pcts = [((DIRECTION[m]*near[m]).rank(pct=True)*100).fillna(50) for m in ms]
        near[f'score_{area}'] = pd.concat(pcts, axis=1).mean(axis=1).round(1)
    total = sum(weights.values())
    near['priority_score'] = sum(weights[a]*near[f'score_{a}'] for a in AREAS)/total
    flagged_weight = sum(near[f'flag_{a}']*weights[a]/total for a in AREAS)
    near['final_score'] = (near['priority_score']-decline_penalty*100*flagged_weight).round(1)
    near['decline_flags'] = near.apply(lambda r: ', '.join(AREA_LABELS[a] for a in AREAS if r[f'flag_{a}']) or '—', axis=1)
    near = near.sort_values(['final_score','overall_rating','miles'], ascending=[False,False,True])
    near['rank'] = np.arange(1,len(near)+1)
    return near


def explanation_table(home, near):
    rows = []
    for area, ms in AREAS.items():
        for m in ms:
            others = near.loc[near['ccn'] != home['ccn'],m].dropna()
            value = home[m]
            comparable = pd.notna(value) and len(others)>0
            rows.append({'Area': AREA_LABELS[area], 'Measure': MEASURE_NAMES[m], 'This home': 'Not reported' if pd.isna(value) else f'{value:.2f}'.rstrip('0').rstrip('.'), 'Nearby median': f'{others.median():.2f}' if len(others) else '—', 'Better than': f'{(DIRECTION[m]*others < DIRECTION[m]*value).mean()*100:.0f}%' if comparable else '—', 'Same as': f'{(others==value).mean()*100:.0f}%' if comparable else '—'})
    return pd.DataFrame(rows)


def flag_group(n):
    return 'No flags' if n==0 else ('1 flag' if n==1 else '2+ flags')


def flag_text(row):
    flags = [SHORT[a] for a in AREAS if row[f'flag_{a}']]
    return '⚠ '+', '.join(flags) if flags else '—'


def area_chart(home):
    areas = list(AREAS)[::-1]
    scores = [home[f'score_{a}'] for a in areas]
    flagged = [bool(home[f'flag_{a}']) for a in areas]
    colour = FLAG_GROUPS[flag_group(sum(flagged))]
    fig = go.Figure(go.Bar(x=scores,y=[AREA_LABELS[a] for a in areas],orientation='h',marker=dict(color=[colour if f else SCORE_COLOUR for f in flagged],cornerradius=4),text=[f'{s:.0f}'+('  ⚠ decline flag' if f else '') for s,f in zip(scores,flagged)],textposition='outside',cliponaxis=False,hoverinfo='skip'))
    fig.add_vline(x=50,line_dash='dash',line_color='#898781')
    fig.add_annotation(x=50,y=1,yref='paper',yanchor='bottom',text='nearby middle',showarrow=False)
    fig.update_layout(height=280,margin=dict(l=10,r=10,t=28,b=10),plot_bgcolor='rgba(0,0,0,0)',xaxis=dict(range=[0,130],tickvals=[0,25,50,75,100],title='Area score (0–100)',automargin=True),yaxis=dict(title='',automargin=True),showlegend=False,bargap=.35)
    return fig


def flag_share_chart(ranked):
    # Share of homes in the search area flagged in each area, against the 20% flagged nationally.
    areas = list(AREAS)[::-1]
    shares = [100 * ranked[f'flag_{a}'].mean() for a in areas]
    # Amber = more flagged homes here than nationally; teal = at or below the national share.
    colours = ['#e8a200' if v > 20 else SCORE_COLOUR for v in shares]
    fig = go.Figure(go.Bar(x=shares,y=[AREA_LABELS[a] for a in areas],orientation='h',marker=dict(color=colours,cornerradius=4),text=[f'{v:.0f}%' for v in shares],textposition='outside',cliponaxis=False,hoverinfo='skip'))
    fig.add_vline(x=20,line_dash='dash',line_color='#898781')
    fig.add_annotation(x=20,y=1,yref='paper',yanchor='bottom',text='20% nationally',showarrow=False)
    fig.update_layout(height=250,margin=dict(l=10,r=10,t=28,b=10),plot_bgcolor='rgba(0,0,0,0)',xaxis=dict(range=[0,max(60,max(shares)+15)],ticksuffix='%',title='Nearby homes flagged for a possible decline',automargin=True),yaxis=dict(title='',automargin=True),showlegend=False,bargap=.35)
    return fig


st.set_page_config(page_title='Nursing Home Finder', layout='wide')
st.markdown("""<style>
.stApp {background:#f7f9f8; color:#172d30;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:2.2rem; padding-bottom:2rem; max-width:1700px;}
[data-testid="stSidebar"] {background:#eef3f1;}
[data-testid="stSidebar"] h2 {font-size:1.15rem;}
[data-testid="stMetric"] {background:white; border:1px solid #dce7e2; border-radius:12px; padding:12px;}
[data-testid="stMetricLabel"] {white-space:normal;}
[data-testid="stMetricValue"] {font-size:1.65rem;}
[data-testid="stVerticalBlockBorderWrapper"] {background:white; border-radius:14px;}
.stButton button {border-radius:9px;}
.stButton button[kind="primary"] {background:#174f50; color:white; border-color:#174f50;}
.facility {display:flex; align-items:center; gap:12px; padding:3px 0;}
.rank-icon {background:#e5f1ed; color:#174f50; border-radius:10px; padding:12px; font-weight:700; flex-shrink:0;}
.facility-name {font-size:16px; font-weight:700; line-height:1.3;}
.facility-meta {font-size:13px; color:#526663; margin-top:5px;}
.score {font-size:30px; font-weight:750; color:#174f50; line-height:1.1; text-align:center;}
.score-label {font-size:12px; color:#526663; text-align:center;}
.flag {display:inline-block; border-radius:6px; padding:4px 8px; font-size:12px; margin:6px 4px 0 0;}
</style>""", unsafe_allow_html=True)
st.title('Nursing homes near you')
try:
    homes, latest_period, release_date, flag_models, covers = load_data()
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error(str(exc))
    st.stop()
st.caption(f'CMS Provider Information, release {release_date} ({latest_period}). This is a student prototype, not medical advice.')
with st.expander('What period does this data describe? (CMS publishes with a delay)'):
    if covers.empty:
        st.caption('No collection intervals available for this release.')
    for _,r in covers.iterrows():
        st.markdown(f'- **{r.source}:** {r.period_start:%b %Y} to {r.period_end:%b %Y}')
    st.caption('Read these as the recent past, not today. The decline flags predict what the next CMS releases will show, so part of a flagged decline may already have happened.')
with st.sidebar:
    st.header('Your search')
    zip_code = st.text_input('ZIP code',value='48104',max_chars=5).strip()
    radius = st.slider('Search radius (miles)',5,100,25,step=5)
    st.divider()
    st.header('Your priorities')
    st.caption('Choose what matters most to your family.')
    choice = st.radio('Priorities',list(PRESETS)+['Custom'],label_visibility='collapsed')
    if choice=='Custom':
        st.caption('Only the relative sizes matter.')
        weights = {a:st.slider(AREA_LABELS[a],0,10,5) for a in AREAS}
    else:
        weights = PRESETS[choice]
        st.caption(' · '.join(f'{SHORT[a]} ×{w}' for a,w in weights.items()))
    st.divider()
    st.header('Predicted decline')
    st.caption('A flag marks a home in the riskiest 20% nationally for a decline in that area in the next CMS releases.')
    penalty_choice = st.radio('Push flagged homes down the list?',list(PENALTY_LEVELS),horizontal=True)
    decline_penalty = PENALTY_LEVELS[penalty_choice]
    hide_flagged = st.checkbox('Hide homes with 2 or more flags',value=False)
if not (zip_code.isdigit() and len(zip_code)==5):
    st.info('Enter a 5-digit ZIP code to start.'); st.stop()
if sum(weights.values())==0:
    st.warning('Give at least one area a weight above 0.'); st.stop()
centre = search_centre(homes,zip_code)
if centre is None:
    st.error(f'No nursing homes found near ZIP {zip_code}.'); st.stop()
distances = miles_between(*centre,homes['lat'],homes['lon']).round(1)
near = homes.loc[distances<=radius].copy()
near['miles'] = distances.loc[near.index]
if len(near)<MIN_NEARBY:
    st.warning(f'Only {len(near)} homes within {radius} miles. Try a larger radius.')
    if near.empty: st.stop()
ranked = score_nearby(near,weights,decline_penalty)
ranked['n_flags'] = ranked[[f'flag_{a}' for a in AREAS]].sum(axis=1)
ranked['flag_group'] = ranked['n_flags'].map(flag_group)
ranked['flags_short'] = ranked.apply(flag_text,axis=1)
shown = ranked[ranked['n_flags']<2] if hide_flagged else ranked
if shown.empty:
    st.warning('No homes match your filters. Try adjusting your search.'); st.stop()
n_pages = max(1,int(np.ceil(len(shown)/PAGE_SIZE)))
search_key = (zip_code,radius,tuple(weights.values()),decline_penalty,hide_flagged)
if st.session_state.get('search_key')!=search_key:
    st.session_state.update(search_key=search_key,page=1,selected=None,last_table=None,last_map=None)
page = min(st.session_state.get('page',1),n_pages)
top = shown.iloc[(page-1)*PAGE_SIZE:page*PAGE_SIZE]

def choose_home(ccn):
    st.session_state['selected'] = ccn

def go_to(new_page):
    st.session_state.update(page=new_page, selected=None, last_map=None)

def page_of(ccn):
    return int(np.flatnonzero(shown['ccn'].to_numpy() == ccn)[0]) // PAGE_SIZE + 1

# The List/Map switch is drawn below; its last value is already in session state.
view = st.session_state.get('view') or 'List'

# Read the map selection before drawing anything, so the list, map and details agree.
map_key = f'map_{page}_{hash(search_key)}'
if view == 'Map':
    state = st.session_state.get(map_key)
    try:
        points = tuple(str(p['customdata']) for p in state['selection']['points'] if p.get('customdata') is not None) if state else ()
    except (KeyError, TypeError):
        points = ()
    if points and points != st.session_state.get('last_map') and points[0] in set(shown['ccn']):
        st.session_state['selected'] = points[0]
        # A grey marker is a home on another page: move to that page so list and map stay in step.
        if page_of(points[0]) != page:
            page = page_of(points[0])
            st.session_state['page'] = page
            top = shown.iloc[(page-1)*PAGE_SIZE:page*PAGE_SIZE]
            map_key = f'map_{page}_{hash(search_key)}'
            points = ()
    st.session_state['last_map'] = points
# No home is selected until the user picks a card or a map marker; until then the details column
# shows a placeholder. Both columns are always there, so the list and map never shift when a home is picked.
selected = st.session_state.get('selected')
if selected not in set(shown['ccn']):
    selected = None
home = shown.loc[shown['ccn'].eq(selected)].iloc[0] if selected is not None else None
COLUMNS = [1, 1.15]

def split_row():
    return st.columns(COLUMNS, gap='large')

# Headings get their own row, so the first card and the details box start at the same height.
results_head, detail_head = split_row()
with results_head:
    head, switch = st.columns([2, 1], vertical_alignment='bottom')
    head.subheader('Recommended homes')
    switch.segmented_control('View', ['List', 'Map'], default='List', key='view', label_visibility='collapsed')
    first, last = (page-1)*PAGE_SIZE + 1, (page-1)*PAGE_SIZE + len(top)
    hint = 'Select a card to see its details.' if view == 'List' else 'Every home is numbered by rank; faded markers are on other pages. Select one to see its details.'
    st.caption(f'Homes {first}–{last} of {len(shown)} · ranked by match score · {hint}')
with detail_head:
    title, close = st.columns([3, 1], vertical_alignment='bottom')
    if home is None:
        title.subheader('Your search area')
        st.caption(f'{len(ranked)} homes within {radius} miles of ZIP {zip_code}. Select a home to see its details.')
    else:
        title.subheader('Home details')
        close.button('← Area overview', on_click=choose_home, args=(None,), width='stretch')
        st.caption('The home selected in the list or on the map.')

results, detail = split_row()
with results:
    if view == 'List':
        for _, row in top.iterrows():
            active = row.ccn == selected
            with st.container(border=True):
                info, score = st.columns([3, 1])
                with info:
                    name = escape(str(row.facility_name))
                    location = escape(f'{row.city}, {row.state} · {row.miles:.1f} miles')
                    stars = f'{row.overall_rating:.0f} ★' if pd.notna(row.overall_rating) else 'Not rated'
                    flags_text = ', '.join(AREA_LABELS[a] for a in AREAS if row[f'flag_{a}'])
                    flag_label = f'⚠ {flags_text}' if flags_text else 'No predicted decline flags'
                    bg, fg = ('#fff0d5', '#865100') if flags_text else ('#e6f2ed', '#245e50')
                    st.markdown(f'<div class="facility"><div class="rank-icon">#{row["rank"]}</div><div><div class="facility-name">{name}</div><div class="facility-meta">{location}</div><span class="flag" style="background:#e9efed;color:#294944">CMS: {stars}</span><span class="flag" style="background:{bg};color:{fg}">{escape(flag_label)}</span></div></div>', unsafe_allow_html=True)
                with score:
                    st.markdown(f'<div class="score">{row.final_score:.0f}</div><div class="score-label">Match score</div>', unsafe_allow_html=True)
                st.button('Selected home' if active else 'View details →', key=f'home_{row.ccn}', type='primary' if active else 'secondary', width='stretch', on_click=choose_home, args=(row.ccn,))
    else:
        fig=go.Figure()
        if home is not None:
            fig.add_trace(go.Scattermap(lat=[home.lat],lon=[home.lon],mode='markers',name='Selected home',marker=dict(size=30,color=SELECT_COLOUR,opacity=.85),hoverinfo='skip'))
        ring_lat,ring_lon=radius_circle(*centre,radius)
        fig.add_trace(go.Scattermap(lat=ring_lat,lon=ring_lon,mode='lines',line=dict(color='#52514e',width=2),hoverinfo='skip',showlegend=False))
        # Every home is numbered and coloured by its flags. Homes on this page are full size;
        # homes on other pages are smaller and faded. Other pages are drawn first so this page sits on top.
        on_page = shown['ccn'].isin(top['ccn'])
        for this_page in (False, True):
            for group,colour in FLAG_GROUPS.items():
                part=shown[on_page.eq(this_page) & shown.flag_group.eq(group)]
                if part.empty: continue
                where = 'this page' if this_page else 'page ' + ((part['rank']-1)//PAGE_SIZE+1).astype(str)
                fig.add_trace(go.Scattermap(
                    lat=part.lat,lon=part.lon,mode='markers+text',name=group,legendgroup=group,
                    showlegend=this_page or not top.flag_group.eq(group).any(),
                    marker=dict(size=20 if this_page else 16,color=colour,opacity=1 if this_page else .45),
                    text=part['rank'].astype(str),textposition='middle center',
                    textfont=dict(color='white',size=11 if this_page else 9),
                    customdata=part.ccn,
                    hovertext='#'+part['rank'].astype(str)+' '+part.facility_name+' · '+part.city+' · '+part.flags_short+' ('+where+')',
                    hovertemplate='%{hovertext}<extra></extra>'))
        fig.update_layout(height=MAP_HEIGHT,margin=dict(l=0,r=0,t=10,b=0),map=dict(style='carto-positron',center=dict(lat=centre[0],lon=centre[1]),zoom=zoom_for_radius(centre[0],radius,MAP_HEIGHT)),legend=dict(orientation='h',y=-.02,yanchor='top',x=0))
        st.plotly_chart(fig,width='stretch',on_select='rerun',selection_mode='points',key=map_key)
    prev, mid, nxt = st.columns([1,1,1])
    prev.button('← Previous', on_click=go_to, args=(page-1,), disabled=page<=1, width='stretch')
    mid.markdown(f"<p style='text-align:center;margin-top:.45rem'>Page {page} of {n_pages}</p>", unsafe_allow_html=True)
    nxt.button('Next →', on_click=go_to, args=(page+1,), disabled=page>=n_pages, width='stretch')

if home is None:
    with detail, st.container(border=True):
        t1, t2 = st.columns(2)
        t1.metric('Homes in search area', len(ranked))
        t2.metric('Median CMS rating nearby', f"{ranked['overall_rating'].median():.0f}★")
        t3, t4 = st.columns(2)
        t3.metric('No decline flags', int((ranked['n_flags']==0).sum()))
        t4.metric('2+ decline flags', int((ranked['n_flags']>=2).sum()))
        st.plotly_chart(flag_share_chart(ranked), width='stretch', config={'displayModeBar': False})
        worst = max(AREAS, key=lambda a: ranked[f'flag_{a}'].mean())
        st.markdown(f"Nationally, 20% of homes are flagged in each area. Here, **{AREA_LABELS[worst].lower()}** "
                    f"has the most flagged homes ({100 * ranked[f'flag_{worst}'].mean():.0f}%). "
                    'Pick a home to see how it compares and what to ask on a visit.')
else:
    with detail, st.container(border=True):
        flags=[a for a in AREAS if home[f'flag_{a}']]
        area_scores={a:home[f'score_{a}'] for a in AREAS}
        st.subheader(f"#{home['rank']} {home['facility_name']}")
        st.caption(f"{home['provider_address']}, {home['city']}, {home['state']} {home['zip5']} · {home['miles']} miles · {home['certified_beds']:.0f} beds · {home['ownership_type']}")
        m1,m2,m3=st.columns(3)
        m1.metric('Match score',f"{home['final_score']:.0f}",help=MATCH_HELP)
        m2.metric('CMS stars',f"{home['overall_rating']:.0f}★")
        m3.metric('Decline flags',len(flags))
        st.plotly_chart(area_chart(home),width='stretch',config={'displayModeBar':False})
        st.markdown(f"Strongest nearby on **{AREA_LABELS[max(area_scores,key=area_scores.get)].lower()}**; weakest on **{AREA_LABELS[min(area_scores,key=area_scores.get)].lower()}**.")
        if flags:
            lifts=flag_models.set_index('area').loc[flags,'test_lift']
            lift_text=f'{lifts.min():.1f}' if round(lifts.min(),1)==round(lifts.max(),1) else f'{lifts.min():.1f}–{lifts.max():.1f}'
            names=', '.join(AREA_LABELS[a].lower() for a in flags)
            with st.container(border=True):
                st.markdown(f'⚠ **Possible decline in {names}.** Homes flagged like this were about {lift_text}× as likely as a typical home to show a decline in the next CMS reports. Treat this as a reason to ask, not to rule the home out.')
                st.markdown('**Questions to ask on a visit**')
                for a in flags: st.markdown(f'- *{AREA_LABELS[a]}:* '+ ' '.join(QUESTIONS[a]))
        else:
            st.info('No decline flags: this home is not among the riskiest 20% in any area.')
        missing=[AREA_LABELS[a].lower() for a,ms in AREAS.items() if any(pd.isna(home[m]) for m in ms)]
        if missing: st.caption(f"Some {', '.join(missing)} measures are not reported; they count as average (50).")
        with st.expander('All 12 measures for this home'):
            st.dataframe(explanation_table(home,ranked),hide_index=True,width='stretch')

with st.expander('How reliable are the decline flags?'):
    rel=flag_models.assign(area=flag_models.area.map(AREA_LABELS))[['area','model','test_lift','test_precision','test_recall','flag_beats_baseline3']].rename(columns={'area':'Area','model':'Model','test_lift':'Lift','test_precision':'Precision','test_recall':'Recall','flag_beats_baseline3':"Beats the home's own trend"})
    st.dataframe(rel.round(2),hide_index=True,width='stretch')
    st.markdown('- **Lift** = how many times more likely a flagged home was to decline in the 2025 test year than a random home.\n- A decline is a drop in staffing hours, a rise in turnover, a new penalty / infection citation / abuse flag, or a quality star lost, reported in the CMS release 6 months later.\n- Flags are signals, not guarantees. Use them as a reason to ask questions, not to rule a home out.\n- Models and thresholds: see Notebook 04.')
with st.expander('How the scores work'):
    st.markdown('- Each measure is ranked against the homes in your search area.\n- Lower is better for turnover, citations, fines, penalties and the abuse icon; higher is better for staffing and quality ratings.\n- A missing measure counts as the nearby middle (50).\n- Each area score is the average of its measures. The match score is the weighted average of the four areas, minus the decline penalty if you turned it on.\n- Ties are broken by CMS overall rating, then distance.\n- Scores are relative: the same home can score differently in a different search area.')
