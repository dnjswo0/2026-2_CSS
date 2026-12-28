# %% 1. 데이터 불러오기
from pathlib import Path
from io import BytesIO
from math import cos, exp, pi, sin
from zipfile import ZipFile

import altair as alt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
RACE_WEIGHTS = ["white", "black", "latino", "asian"]
KNOWN_RACES = RACE_WEIGHTS + ["mixed"]
RACE_ORDER = KNOWN_RACES + ["unknown"]
WEIGHT_COLUMNS = {race: f"weight_{race}" for race in RACE_ORDER}
PALETTE = ["#6F92B9", "#CC8C72", "#C4AD59", "#56A99B", "#AC90B8", "#879399"]
YEARS = list(range(2012, 2027))
GROUP_LABELS = {
    "General": "General",
    "Pop&Dance/Electronic": "Pop·Dance",
    "Rock, Metal & Alternative": "Rock·Metal",
    "R&B, Rap & Spoken Word Poetry": "R&B·Rap",
    "Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater": "Jazz·Trad. Pop",
    "Country & American Roots": "Country·Roots",
    "Gospel & Contemporary Christian": "Gospel",
    "Latin, Global, Reggae & New Age, Ambient or Chant": "Latin·Global",
    "Children's, Comedy, Audio Books, Visual Media & Music Video/Film": "Children’s·Media",
}



def ordered_groups(groups):
    present = set(groups)
    return [group for group in GROUP_LABELS if group in present] + sorted(present.difference(GROUP_LABELS))


@st.cache_data(show_spinner="통합 데이터를 불러오는 중입니다.")
def load_data(data_path, legacy_path, data_modified_ns, legacy_modified_ns):
    # 두 파일의 수정 시각을 캐시 키에 포함합니다.
    rows = pd.read_excel(data_path, sheet_name="Analysis", keep_default_na=False)
    required = {"entry_id", "year", "group", "category", "title", "winner",
                "artist_name", "group_race_status", "composition_with_legacy", *RACE_WEIGHTS}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"{data_path.name}에 필요한 열이 없습니다: {', '.join(sorted(missing))}")
    rows["year"] = pd.to_numeric(rows["year"], errors="raise")
    if rows["year"].isna().any() or rows["year"].mod(1).ne(0).any():
        raise ValueError("year에는 정수 연도만 있어야 합니다.")
    rows["year"] = rows["year"].astype(int)
    rows["winner"] = pd.to_numeric(rows["winner"], errors="raise")
    if not rows["winner"].isin([0, 1]).all():
        raise ValueError("winner에는 후보 0, 수상 1만 있어야 합니다.")
    rows["winner"] = rows["winner"].astype(int)
    rows = rows.loc[rows["year"].between(YEARS[0], YEARS[-1])].copy()
    if rows.empty:
        raise ValueError("2012~2026년 분석 데이터가 없습니다.")

    legacy = pd.read_excel(legacy_path, sheet_name="Analysis",
                           usecols=["artist_name", "race_ethnicity"], keep_default_na=False)
    legacy["artist_name"] = legacy["artist_name"].str.strip()
    legacy["race_ethnicity"] = legacy["race_ethnicity"].str.strip().str.lower()
    legacy = legacy.loc[legacy["race_ethnicity"].isin(KNOWN_RACES)].drop_duplicates()
    if legacy["artist_name"].duplicated().any():
        raise ValueError(f"{legacy_path.name}에서 같은 아티스트의 인종 분류가 서로 다릅니다.")

    # 집계 가능한 수치 가중치를 우선 사용하고, 없으면 확인된 단일 분류로 보완합니다.
    eligible = rows["composition_with_legacy"].str.strip().str.lower().eq("yes")
    group_race = rows["group_race_status"].str.strip().str.lower()
    group_race = group_race.where(eligible & group_race.isin(KNOWN_RACES))
    weights = rows[RACE_WEIGHTS].apply(pd.to_numeric, errors="coerce")
    totals = weights.sum(axis=1)
    has_weights = eligible & weights.ge(0).all(axis=1) & weights.le(1).all(axis=1) & totals.gt(0)
    legacy_race = rows["artist_name"].str.strip().map(legacy.set_index("artist_name")["race_ethnicity"])
    fallback = group_race.fillna(legacy_race).fillna("unknown")
    analysis_weights = pd.DataFrame({race: fallback.eq(race).astype(float) for race in RACE_ORDER})
    analysis_weights.loc[has_weights, :] = 0.0
    analysis_weights.loc[has_weights, RACE_WEIGHTS] = weights.loc[has_weights].div(totals.loc[has_weights], axis=0)
    return rows.join(analysis_weights.rename(columns=WEIGHT_COLUMNS))


def load_dashboard_data():
    data_path = BASE_DIR / "integrated_add.xlsx"
    legacy_path = BASE_DIR / "integrated.xlsx"
    try:
        return load_data(data_path, legacy_path, data_path.stat().st_mtime_ns,
                         legacy_path.stat().st_mtime_ns)
    except (OSError, ImportError, ValueError, KeyError) as error:
        st.error(f"데이터를 읽지 못했습니다: {error}")
        st.info("앱과 같은 폴더에 integrated_add.xlsx와 integrated.xlsx가 있는지, "
                "두 파일에 Analysis 시트가 있는지 확인하세요.")
        st.stop()

# %% 2. 원본 노트북의 집계 기준을 함수로 정리
def weighted_counts(rows, keys, races, key_index):
    columns = {WEIGHT_COLUMNS[race]: race for race in races}
    return (rows.groupby(keys)[list(columns)].sum().reindex(key_index, fill_value=0)
            .rename(columns=columns).round(8))


def distribution_table(rows, keys, races, key_index):
    """집계에 포함된 인종 범주의 가중 등장 건수와 구성비를 계산합니다."""
    counts = weighted_counts(rows, keys, races, key_index)
    table = counts.rename_axis(columns="race_ethnicity").stack().rename("artist_count").reset_index()
    table["total_count"] = table.groupby(keys)["artist_count"].transform("sum")
    table["race_pct"] = (table["artist_count"] / table["total_count"].replace(0, float("nan")) * 100).round(3)
    return table


def comparison(rows, category_index, races):
    """비교표의 전체 건수와 asian_pct 분모에는 unknown도 포함합니다."""
    keys = ["year", "group", "category"]
    totals = rows.groupby(keys).size().reindex(category_index, fill_value=0)
    counts = weighted_counts(rows, keys, races, category_index)
    counts.insert(0, "total_artists", totals)
    counts["asian_pct"] = (counts["asian"] / totals.replace(0, float("nan")) * 100).round(2)
    return counts.reset_index()


def conversion_table(nominees, winners, column):
    keys = ["year", column]
    totals = [source.groupby(keys)["artist_count"].sum().rename(label)
              for source, label in [(nominees, "nominees"), (winners, "winners")]]
    table = pd.concat(totals, axis=1)
    table["conversion_pct"] = (table["winners"] / table["nominees"].replace(0, float("nan")) * 100).round(2).fillna(0)
    return table.reset_index()


def build_tables(rows, years, races):
    rows = rows.assign(period=f"{years[0]}-{years[-1]}")
    winners = rows.loc[rows["winner"].eq(1)]
    known_races = [race for race in races if race != "unknown"]
    groups = ordered_groups(rows["group"])
    tables = {}
    for suffix, keys in [("all", ["period"]), ("year", ["year"]),
                         ("group", ["group"]), ("year_group", ["year", "group"])]:
        if suffix == "year":
            index = pd.Index(years, name="year")
        elif suffix == "group":
            index = pd.Index(groups, name="group")
        elif suffix == "year_group":
            index = pd.MultiIndex.from_product([years, groups], names=keys)
        else:
            index = rows.groupby(keys).size().index
        for kind, source in [("nominee", rows), ("winner", winners)]:
            tables[f"{kind}_{suffix}"] = distribution_table(source, keys, known_races, index)
    group_rank = {group: i for i, group in enumerate(groups)}
    category_keys = ["year", "group", "category"]
    categories = rows[category_keys].drop_duplicates().sort_values(
        category_keys, key=lambda values: values.map(group_rank) if values.name == "group" else values
    )
    index = pd.MultiIndex.from_frame(categories)
    tables["nominee_comparison"] = comparison(rows, index, races)
    tables["winner_comparison"] = comparison(winners, index, races)
    nominees_by_year, winners_by_year = tables["nominee_year"], tables["winner_year"]
    tables["conversion_race_detail"] = conversion_table(nominees_by_year, winners_by_year, "race_ethnicity")
    binary = []
    for yearly in (nominees_by_year, winners_by_year):
        in_binary = yearly.loc[yearly["race_ethnicity"].isin(RACE_WEIGHTS)]
        binary.append(in_binary.assign(asian_status=in_binary["race_ethnicity"].where(
            in_binary["race_ethnicity"].eq("asian"), "non_asian")))
    tables["conversion_asian_detail"] = conversion_table(*binary, "asian_status")
    for name, column, labels in [("race", "race_ethnicity", known_races),
                                  ("asian", "asian_status", ["asian", "non_asian"])]:
        tables[f"conversion_{name}"] = (tables[f"conversion_{name}_detail"]
            .pivot(index="year", columns=column, values="conversion_pct")
            .reindex(columns=labels).rename_axis(columns=None).reset_index())
    return tables


def csv_bytes(table):
    return table.to_csv(index=False).encode("utf-8-sig")


def tables_zip(tables):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, table in tables.items():
            archive.writestr(f"{name}.csv", csv_bytes(table))
    return buffer.getvalue()

# %% 3. 대화형 그래프
def race_color(races):
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(races))]
    return alt.Color("race_ethnicity:N", title="인종 분류", sort=races,
                     scale=alt.Scale(domain=races, range=colors), legend=alt.Legend(orient="bottom"))


def distribution_chart(table, x, races, yearly=False):
    base = alt.Chart(table).encode(
        x=alt.X(f"{x}:{'O' if yearly else 'N'}", title="연도" if yearly else "인종 분류", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("race_pct:Q", title="구성비 (%)", scale=alt.Scale(domain=[0, 100])),
        color=race_color(races),
        tooltip=[alt.Tooltip("race_ethnicity:N", title="분류"),
                 alt.Tooltip("artist_count:Q", title="인종 가중치 합", format=",.2f"),
                 alt.Tooltip("total_count:Q", title="분모 건수", format=","),
                 alt.Tooltip("race_pct:Q", title="구성비 (%)", format=".3f")])
    if yearly:
        base = base.encode(xOffset=alt.XOffset("race_ethnicity:N", sort=races),
                           tooltip=[alt.Tooltip("year:O", title="연도"),
                                    alt.Tooltip("race_ethnicity:N", title="분류"),
                                    alt.Tooltip("artist_count:Q", title="인종 가중치 합", format=",.2f"),
                                    alt.Tooltip("total_count:Q", title="분모 건수"),
                                    alt.Tooltip("race_pct:Q", title="구성비 (%)", format=".3f")])
    return base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).properties(height=340)


def conversion_chart(table):
    bars_data = table.melt(id_vars=["year"], value_vars=["nominees", "winners"],
                           var_name="kind", value_name="artist_count")
    bars = alt.Chart(bars_data).mark_bar().encode(
        x=alt.X("year:O", title="연도", axis=alt.Axis(labelAngle=-45)),
        xOffset=alt.XOffset("kind:N", sort=["nominees", "winners"]),
        y=alt.Y("artist_count:Q", title="아티스트 등장 가중치 합"),
        color=alt.Color("kind:N", title="기록 유형", scale=alt.Scale(
            domain=["nominees", "winners"], range=["#A3CBF3", "#F7CDC1"]),
            legend=alt.Legend(orient="bottom")),
        tooltip=["year:O", "kind:N", alt.Tooltip("artist_count:Q", title="가중치 합", format=",.2f")])
    line = alt.Chart(table).mark_line(color="#303946", point=True).encode(
        x=alt.X("year:O", title="연도"),
        y=alt.Y("conversion_pct:Q", title="수상전환율 (%)", axis=alt.Axis(orient="right"), scale=alt.Scale(domain=[0, 100])),
        tooltip=["year:O", alt.Tooltip("nominees:Q", title="후보 가중치 합", format=",.2f"),
                 alt.Tooltip("winners:Q", title="수상 가중치 합", format=",.2f"),
                 alt.Tooltip("conversion_pct:Q", format=".2f")])
    return alt.layer(bars, line).resolve_scale(y="independent").properties(height=300)


def render_distribution(tables, kind, races, groups):
    label = "후보" if kind == "nominee" else "수상"
    st.subheader(f"전체 {label} 구성비")
    st.altair_chart(distribution_chart(tables[f"{kind}_all"], "race_ethnicity", races), width="stretch")
    st.subheader(f"연도별 {label} 구성비")
    st.altair_chart(distribution_chart(tables[f"{kind}_year"], "year", races, yearly=True), width="stretch")
    with st.expander(f"부문별 {label} 구성비"):
        columns = st.columns(2)
        for i, group in enumerate(groups):
            table = tables[f"{kind}_group"]
            table = table.loc[table["group"].eq(group) & table["artist_count"].gt(0)]
            with columns[i % 2]:
                st.markdown(f"**{group}**")
                if table.empty:
                    st.info("분류가 확인된 등장 기록이 없습니다.")
                    continue
                donut = alt.Chart(table).mark_arc(innerRadius=65).encode(
                    theta=alt.Theta("artist_count:Q"), color=race_color(races),
                    tooltip=["race_ethnicity:N", alt.Tooltip("artist_count:Q", title="가중치 합", format=",.2f"), "total_count:Q",
                             alt.Tooltip("race_pct:Q", title="구성비 (%)", format=".3f")]).properties(height=280)
                st.altair_chart(donut, width="stretch")

# %% 4. 연구질문 챕터
# [챕터 구성] 아래 큰따옴표 안의 글을 수정하면 화면의 설명이 바뀝니다.
# 노션의 검은 본문은 유지하고, 파란 지시문은 화면 기능으로 반영했습니다.
def show_research_question():
    st.title("연구 질문")
    st.subheader(r"**📌연구 질문: 그래미는 아시아인을 차별하는가?**")
    st.image(
        str(BASE_DIR / "photo_1.avif"),
        caption="출처: Grammys 홈페이지(https://www.grammy.com/news/2027-grammys-full-nominations-full-winners-nominees-list/)",
        width=700,
    )
    st.markdown(
        r"""
        그래미는 ‘화이트 그래미(White Grammy)’라고 불리는 등 지속적으로 비백인에 대한 인종차별 의혹을 받아왔다.

        CNN(2021)의 연구진이 2012년부터 2020년까지 빌보드 차트 상위권에 오른 아티스트에 대해 분석한 결과, 흑인이 약 **38**%를 차지했지만, 같은 기간 그래미상 주요 부문 후보에는 26.7%만 지명되었으며, 2021년 그래미상 주요 부문 후보 중 흑인은 **24**%에 불과하다는 것을 발견하였다. 또한 지난 9년간 그래미상 주요 4개 부문에서 실제로 수상한 흑인 아티스트는 단 4명뿐이었다고 발혔다.

        흑인 아티스트에 대한 차별에 더해, 최근 2027 그래미 어워즈에서는 아시아 팝 음악을 별도 범주로 분류하는 부문 신설 논란이 불거졌다.

        2027년 제69회 그래미 어워즈에 신설된 부문은 Best Asian Pop Music Performance, Best Latin Song, Best Traditional Pop Vocal Performance, Best R&B Collaboration or Duo/Group Performance, Best Traditional Folk Album 총 5개이다.  이 중 **Best Asian Pop Music Performance**는 케이팝과 일본의 제이팝, 중화권 시(C)팝 등 아시아 시장의 현대 대중음악을 대상으로 하며, 하나 이상의 아시아 언어가 곡에서 의미 있는 비중으로 사용되어야 하고 전곡이 영어로 된 노래의 경우 대상에서 제외된다. 지난 2021년부터 2023년까지 그래미에 노미네이트되어 왔던 방탄소년단은 “음악이 지역이나 언어로 나뉘기보다 음악 자체로 듣고 사랑받기를 바란다”라고 밝혔다. 아시아 팝 부문 신설은 아시아 아티스트에 대한 차별로 해석될 수 있는 여지를 남긴다.

        이에 본 대시보드에서는 그래미 어워즈가 **아시아인, 특히 아시아 아티스트**에게 불리하게 작동하는지, 그래미 어워즈의 후보와 수상자의 인종별 분포를 통해 살펴보고자 한다.
        """
    )

    # 참고문헌은 st.caption()으로 작은 회색 글씨로 표시합니다.
    st.caption(
        r"""


        **참고문헌**

        이정국. (2026.10.02). BTS가 보이콧했는데도…그래미 ‘아시안 팝’ 부문 유지. 한겨레. [https://www.hani.co.kr/arti/culture/music/1280576.html](https://www.hani.co.kr/arti/culture/music/1280576.html)

        Chauncey Alcorn. (MAR 10, 2021). The Grammys rarely award chart-topping Black artists with top honors, new study finds. CNN. [https://edition.cnn.com/2021/03/09/media/grammys-diversity/index.html](https://edition.cnn.com/2021/03/09/media/grammys-diversity/index.html)
        """
    )

# %% 5. 데이터 수집 챕터
# [챕터 구성] 설명 문장과 표의 행을 이 셀에서 직접 수정할 수 있습니다.
def show_data_collection():
    data = load_dashboard_data()
    st.title("데이터 수집")
    st.subheader("1. Grammy Winners and Nominees")
    st.markdown(
        r"""
        최근 15년간(2012\~2026) **Grammy Winners and Nominees** 기록을 분석 대상으로 하였다.

        분석 기간을 2012년부터 2026으로 한정한 이유는, 그래미가 2012년 어워즈부터 모든 장르와 분야에 걸쳐 그래미 부문을 재편했기 때문이다. 그래미의 announcement에 따르면, 2012년 제 54회 그래미 어워즈에서 시상하는 부문은 기존 109개에서 78개로 조정하였고, 성별 구분을 폐지하였으며, 각 부문이 성립되기 위한 최소 출품작(아티스트 기준) 요건이 기존 25개에서 40개로 상향 조정되었다.

        _(관련 링크: [THE RECORDING ACADEMY® CONTINUES EVOLUTION OF GRAMMY® AWARDS PROCESS \| Grammy](https://www.grammy.com/news/recording-academy-continues-evolution-grammy-awards-process/))_


        분석 대상은 아래와 같은 기준에 따라 선정하였다.

        - 2012\~2026년 그래미 어워즈를 대상으로 수집한 세부 부문
        - 기간 중 명칭이 바뀐 세부 부문은 수집 파일에 기록된 당시 이름으로 표시하였다.
        - 아티스트/퍼포머에게 수상하는 부문  
        (예시로, General 부문 중 Song of the Year는 songwriter에게 수상하는 부문으로, 분석에서 제외하였다.)
        - General, Pop & Dance/Electronic, Rock, Metal & Alternative, R&B, Rap & Spoken Word Poetry, Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater, Country & American Roots, Gospel & Contemporary Christian, Latin, Global, Reggae & New Age, Ambient or Chant, Children's, Comedy, Audio Books, Visual Media & Music Video/Film, 총 9개 부문에 해당하면서 위 조건을 만족하는 부문  
        (Package, Notes & Historical, Production, Engineering, Composition & Arrangement, Classical은 분석에서 제외하였다.)


        그래미 전체 부문과 본 분석의 대상이 되는 부문은 아래와 같다.
        """
    )

    # 수집 파일에 있는 부문·세부 부문 조합을 분석 대상으로 표시합니다.
    category_rows = [
        ["General","Record of the Year"],
        ["General","Album of the Year"],
        ["General","Song of the Year"],
        ["General","Best New Artist"],
        ["General","Producer of the Year, Non-Classical"],
        ["General","Songwriter of the Year, Non-Classical"],
        ["Pop & Dance/Electronic","Best Pop Solo Performance"],
        ["Pop & Dance/Electronic","Best Pop Duo/Group Performance"],
        ["Pop & Dance/Electronic","Best Pop Vocal Album"],
        ["Pop & Dance/Electronic","Best Dance/Electronic Recording"],
        ["Pop & Dance/Electronic","Best Dance Pop Recording"],
        ["Pop & Dance/Electronic","Best Dance/Electronic Album"],
        ["Pop & Dance/Electronic","Best Remixed Recording, Non-Classical"],
        ["Rock, Metal & Alternative","Best Rock Performance"],
        ["Rock, Metal & Alternative","Best Metal Performance"],
        ["Rock, Metal & Alternative","Best Rock Song"],
        ["Rock, Metal & Alternative","Best Rock Album"],
        ["Rock, Metal & Alternative","Best Alternative Music Performance"],
        ["Rock, Metal & Alternative","Best Alternative Music Album"],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Solo Performance"],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Collaboration or Duo/Group Performance"],
        ["R&B, Rap & Spoken Word Poetry","Best Traditional R&B Performance"],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Song"],
        ["R&B, Rap & Spoken Word Poetry","Best Progressive R&B Album"],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Album"],
        ["R&B, Rap & Spoken Word Poetry","Best Rap Performance"],
        ["R&B, Rap & Spoken Word Poetry","Best Melodic Rap Performance"],
        ["R&B, Rap & Spoken Word Poetry","Best Rap Song"],
        ["R&B, Rap & Spoken Word Poetry","Best Rap Album"],
        ["R&B, Rap & Spoken Word Poetry","Best Spoken Word Poetry Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Jazz Performance"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Jazz Vocal Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Jazz Instrumental Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Large Jazz Ensemble Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Latin Jazz Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Alternative Jazz Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Traditional Pop Vocal Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Traditional Pop Vocal Performance"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Contemporary Instrumental Album"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Musical Theater Album"],
        ["Country & American Roots","Best Country Solo Performance"],
        ["Country & American Roots","Best Country Duo/Group Performance"],
        ["Country & American Roots","Best Country Song"],
        ["Country & American Roots","Best Contemporary Country Album"],
        ["Country & American Roots","Best Traditional Country Album"],
        ["Country & American Roots","Best American Roots Performance"],
        ["Country & American Roots","Best Americana Performance"],
        ["Country & American Roots","Best American Roots Song"],
        ["Country & American Roots","Best Americana Album"],
        ["Country & American Roots","Best Bluegrass Album"],
        ["Country & American Roots","Best Traditional Blues Album"],
        ["Country & American Roots","Best Contemporary Blues Album"],
        ["Country & American Roots","Best Contemporary Folk Album"],
        ["Country & American Roots","Best Traditional Folk Album"],
        ["Country & American Roots","Best Regional Roots Music Album"],
        ["Gospel & Contemporary Christian","Best Gospel Performance/Song"],
        ["Gospel & Contemporary Christian","Best Contemporary Christian Music Performance/Song"],
        ["Gospel & Contemporary Christian","Best Gospel Album"],
        ["Gospel & Contemporary Christian","Best Contemporary Christian Music Album"],
        ["Gospel & Contemporary Christian","Best Roots Gospel Album"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Latin Song"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Latin Pop Album"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Música Urbana Album"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Latin Rock or Alternative Album"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Música Mexicana Album (including Tejano)"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Tropical Latin Album"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Global Music Performance"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best African Music Performance"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Global Music Album"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Reggae Album"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best New Age, Ambient Or Chant Album"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Children's Music Album"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Comedy Album"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Audio Book, Narration & Storytelling Recording"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Compilation Soundtrack for Visual Media"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Score Soundtrack Album for Visual Media"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Score Soundtrack for Video Games and Other Interactive Media"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Song Written for Visual Media"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Music Video"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Music Film"],
        ["Package, Notes & Historical","Best Album Cover"],
        ["Package, Notes & Historical","Best Recording Package"],
        ["Package, Notes & Historical","Best Album Notes"],
        ["Package, Notes & Historical","Best Historical Album"],
        ["Production, Engineering, Composition & Arrangement","Best Engineered Album, Non-Classical"],
        ["Production, Engineering, Composition & Arrangement","Best Engineered Album, Classical"],
        ["Production, Engineering, Composition & Arrangement","Producer of the Year, Classical"],
        ["Production, Engineering, Composition & Arrangement","Best Immersive Audio Album"],
        ["Production, Engineering, Composition & Arrangement","Best Instrumental Composition"],
        ["Production, Engineering, Composition & Arrangement","Best Arrangement, Instrumental or A Cappella"],
        ["Production, Engineering, Composition & Arrangement","Best Arrangement, Instruments and Vocals"],
        ["Classical","Best Orchestral Performance"],
        ["Classical","Best Opera Recording"],
        ["Classical","Best Choral Performance"],
        ["Classical","Best Chamber Music/Small Ensemble Performance"],
        ["Classical","Best Classical Instrumental Solo"],
        ["Classical","Best Classical Solo Vocal Album"],
        ["Classical","Best Classical Compendium"],
        ["Classical","Best Contemporary Classical Composition"],
    ]
    category_columns = ["부문", "세부 부문"]
    observed = data[["group", "category"]].drop_duplicates().set_axis(category_columns, axis=1)
    observed["부문"] = observed["부문"].replace({"Pop&Dance/Electronic": "Pop & Dance/Electronic"})
    # 대소문자만 다른 시상명은 기존 표의 표기를 사용합니다.
    observed_keys = {(group, category.casefold()) for group, category in observed.itertuples(index=False)}
    reference_keys = {(group, category.casefold()) for group, category in category_rows}
    category_rows.extend(
        (group, category) for group, category in observed.itertuples(index=False)
        if (group, category.casefold()) not in reference_keys
    )
    group_order = {group: i for i, group in enumerate(dict.fromkeys(group for group, _ in category_rows))}
    category_rows.sort(key=lambda row: group_order[row[0]])
    category_table = pd.DataFrame(
        [(group, category, "O" if (group, category.casefold()) in observed_keys else "")
         for group, category in category_rows],
        columns=category_columns + ["분석 대상 선정 여부"],
    )
    st.dataframe(category_table, hide_index=True, height=600, width="stretch")
    st.divider()
    event_count = data[["year", "group", "category"]].drop_duplicates().shape[0]
    st.write(
        f"2012~2026년 {data['group'].nunique()}개 부문의 연도·세부 부문 조합 {event_count:,}개에서 "
        f"아티스트 등장 기록 {len(data):,}건과 아티스트·팀 {data['artist_name'].nunique():,}개를 수집하였다."
    )
    st.markdown(
        r"""
        Python에서 Selenium과 BeautifulSoup 라이브러리를 활용해 Grammy 홈페이지의 “Grammy Award Categories & Fields for Winners and Nominees”의 정보를 스크래핑하였다.

        시상 연도, 작품명, 아티스트 이름, 크레딧, 수상 여부, 부문과 세부 부문 등을 수집하였고, 작품에 기록된 아티스트 이름과 그래미 사이트의 아티스트 이름이 달라 연결되지 않은 경우에는 직접 링크를 찾아 기록하였다. 후보·수상 기록은 분석 결과의 비교표·원자료 탭에서 확인할 수 있다.
        """
    )
    st.divider()
    st.subheader("2. 아티스트의 인종 정보")
    st.markdown(
        """
        인종 분류는 **white, black, latino, asian, mixed** 총 5개의 범주를 사용한다.

        피드백을 반영하여 **한 아티스트가 여러 인종 범주에 포함**될 수 있도록 원자료의 코딩 방식을 수정하였다. 한 아티스트가 단일 인종에 해당하는 경우 white, black, latino, asian 중 해당하는 범주에 1을 부여하였다. 여러 인종에 해당하는 경우에는 각 범주에 가중치를 나누어 부여하였다.

        예를 들어 white와 asian에 해당하면 각각 0.5, white·black·asian에 해당하면 각각 0.33, 0.33, 0.34를 부여하였다. 세 범주에 가중치를 배분할 때는 그래미에서 상대적으로 적게 나타나는 latino와 asian을 더 반영하기 위해, 이들 중 해당하는 마지막 범주에 0.01을 더하였다. 아티스트 한 명에게 배정한 인종 가중치의 합은 1이 되도록 하였다.

        구성비 집계가 가능하다고 표시된 기록은 수치 가중치를 우선 합산하였다. 수치 가중치가 없는 경우 확인된 그룹 분류나 기존 인종 분류에 1을 배정하였다. 세부 가중치 없이 mixed로만 확인된 기록은 mixed에, 인종 정보가 없는 기록은 unknown에 배정하였다.

        추가로 조사한 다음 5개 부문은 시간상의 이유로 인종 정보에 NaN(결측값)이 많이 나타났다.

        - Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater
        - Country & American Roots
        - Gospel & Contemporary Christian
        - Latin, Global, Reggae & New Age, Ambient or Chant
        - Children's, Comedy, Audio Books, Visual Media & Music Video/Film

        인종별 구성비와 검정에는 인종 정보가 확인된 기록을 사용하였다.
        """
    )
    known_count = data[WEIGHT_COLUMNS["unknown"]].eq(0).sum()
    st.write(
        f"그 결과 인종 정보가 확인된 아티스트 등장 기록은 {known_count:,}건, "
        f"unknown으로 처리된 기록은 {len(data) - known_count:,}건이었다."
    )

# %% 6. 데이터 분석 챕터와 작은 예시
def show_small_example(chart, label):
    # 왼쪽 열에 높이 240px의 작은 그래프를 표시합니다.
    chart_column, empty_column = st.columns([3, 1])
    with chart_column:
        st.caption(label)
        st.altair_chart(chart.properties(height=250), width="stretch")
    st.caption("자세한 그래프는 왼쪽의 '분석 결과' 챕터에서 확인 가능")


def make_group_example(table, plot_races, group):
    example = table.loc[table["group"].eq(group) & table["artist_count"].gt(0)]
    return alt.Chart(example).mark_arc(innerRadius=55).encode(
        theta=alt.Theta("artist_count:Q"),
        color=race_color(plot_races),
        tooltip=["race_ethnicity:N", alt.Tooltip("artist_count:Q", title="가중치 합", format=",.2f"), "total_count:Q",
                 alt.Tooltip("race_pct:Q", title="구성비 (%)", format=".3f")],
    )


def show_data_analysis():
    st.title("데이터 분석")

    st.markdown(
        r"""
        Grammy Winners & Nominees와 아티스트 인종 정보를 결합하여 아래와 같이 분석을 수행하였다.
        """
    )    

    st.subheader("1-1. 비교표")
    st.markdown(
        r"""
        각 연도·부문별로 후보·수상 기록의 인종 가중치 합과 아시아계 구성비를 계산하였다.

        같은 아티스트가 여러 작품에 등장하면 작품별로 기록한다. 한 기록에 white와 asian이 각각 0.5이면 두 범주에 0.5씩 더한다. 비교표의 아시아계 구성비는 인종 미확인 기록을 포함한 전체 등장 건수를 분모로 한다.
        """
    )

    # 노션 요청: 2026년 후보 비교표 하나를 삽입합니다.
    data = load_dashboard_data()
    plot_races = KNOWN_RACES
    tables = build_tables(data, YEARS, RACE_ORDER)
    st.caption("예시: 2026년 후보 비교표")
    example_comparison = tables["nominee_comparison"]
    example_comparison = example_comparison.loc[example_comparison["year"].eq(2026)]
    st.dataframe(example_comparison, hide_index=True, height=300, width="stretch")
    st.caption("자세한 그래프는 왼쪽의 '분석 결과' 챕터에서 확인 가능")

    st.divider()

    st.subheader("1-2. 수상전환율")
    st.markdown(
        r"""
        $$
        \text{수상전환율(\%)} =
        \frac{\text{수상 기록의 인종 가중치 합}}
            {\text{후보 기록의 인종 가중치 합}}
        \times 100
        $$
        """
    )
    st.markdown(
        r"""
        수상전환율은 각 인종 범주의 후보 가중치 중 수상 기록에 해당하는 비율이다.

        **인종별 수상전환율**:  
        각 인종의 연도별 수상전환율은 꺾은선으로, 후보·수상 기록의 가중치 합은 막대로 표시하였다.

        **아시아계/비아시아계 수상전환율**:  
        asian 가중치의 전환율과 white·black·latino 가중치를 합한 전환율을 비교하였다. 세부 가중치가 없는 mixed 기록과 인종 미확인 기록은 이 비교에서 제외하였다.

        - 인종별 수상전환율이 어떻게 나타나는지 알아보기 위해 아래와 같이 시각화하였다.

        **각 연도별 수상전환율(인종별) 변화**
        """
    )

    # 노션 요청: 인종별 수상전환율 예시 하나를 작게 표시합니다.
    # 다른 분류를 보려면 아래 "asian"을 "white", "black" 등으로 바꾸세요.
    example_conversion = tables["conversion_race_detail"]
    example_conversion = example_conversion.loc[example_conversion["race_ethnicity"].eq("asian")]
    show_small_example(conversion_chart(example_conversion), "예시 · asian · 2012–2026년 후보·수상 가중치 합과 수상전환율")

    st.divider()

    st.subheader("1-3. 인종별 수상 및 후보 비율")
    st.markdown(
        r"""
        인종별 수상(Winners)비율이 어떻게 나타나는지 알아보기 위해 아래와 같이 시각화하였다.

        - **전체 연도&부문에서 인종별 수상 비율 구성 (전체 연도 및 부문 합산)**
        """
    )

    show_small_example(
        distribution_chart(tables["winner_all"], "race_ethnicity", plot_races),
        "예시: 2012–2026년 전체 부문 합산 수상 구성비",
    )

    st.markdown(
        r"""
        - **각 연도별 수상 비율(인종별) 변화**
        """
    )

    show_small_example(
        distribution_chart(tables["winner_year"], "year", plot_races, yearly=True),
        "예시: 2012–2026년 연도별 수상 구성비",
    )

    st.markdown(
        r"""
        - **각 부문별 수상 비율(인종별) 구성**
        """
    )

    groups = ordered_groups(data["group"])
    example_group = st.selectbox("예시 부문", groups, index=groups.index("General") if "General" in groups else 0)
    show_small_example(
        make_group_example(tables["winner_group"], plot_races, example_group),
        f"예시: {example_group} 수상 구성비",
    )
    st.markdown("-------------------------")
    st.markdown(
        r"""
        인종별 후보(Nominees)비율이 어떻게 나타나는지 알아보기 위해 아래와 같이 시각화하였다.

        - **전체 연도&부문에서 인종별 후보 비율 구성 (전체 연도 및 부문 합산)**
        """
    )

    show_small_example(
        distribution_chart(tables["nominee_all"], "race_ethnicity", plot_races),
        "예시: 2012–2026년 전체 부문 합산 후보 구성비",
    )

    st.markdown(
        r"""
        - **각 연도별 후보 비율(인종별) 변화**
        """
    )

    show_small_example(
        distribution_chart(tables["nominee_year"], "year", plot_races, yearly=True),
        "예시: 2012–2026년 연도별 후보 구성비",
    )

    st.markdown(
        r"""
        - **각 부문별 후보 비율(인종별) 구성**
        """
    )

    show_small_example(
        make_group_example(tables["nominee_group"], plot_races, example_group),
        f"예시: {example_group} 후보 구성비",
    )


    st.divider()
    st.subheader("2-1. 레이더 차트(Radar Chart)")
    st.markdown(
        """
        2012~2026년 전체 기록을 합산하여, 인종별 후보·수상 구성비가 어느 부문에서 상대적으로 높게 나타나는지 살펴보았다. 레이더 차트의 아홉 꼭짓점은 본 분석에서 조사한 그래미 9개 부문을 나타낸다.

        각 부문의 인종 정보가 확인된 전체 후보 또는 수상 기록을 분모로, 해당 인종의 가중치 합을 분자로 삼았다. 구성비가 높을수록 꼭짓점은 중심에서 멀어진다. 모든 인종 범주에 동일한 0~100% 눈금을 적용하였다.
        """
    )

    st.subheader("2-2. 카이제곱 독립성 검정")
    st.markdown(
        """
       그래미 후보로 오른 아티스트의 인종 범주와 수상 여부가 관련되어 있는지 살펴보기 위해 피어슨 카이제곱 독립성 검정을 수행하였다. 2012~2026년 9개 부문에서 인종 분류가 확인된 후보 등장 기록 2,066건을 대상으로, 다섯 인종 범주의 가중치 합을 수상·비수상으로 나누어 5×2 교차표를 만들었다.

       귀무가설은 인종 범주와 수상 여부가 독립이라는 것이다. 즉, 다섯 인종 범주의 후보가 수상으로 이어지는 비율이 모두 같다고 가정하였다. 대립가설은 적어도 한 인종 범주의 수상률이 다르다는 것이다.

       전체 후보 등장 기록 2,066건 중 437건이 수상하여 전체 수상률은 21.15%였다. 귀무가설에 따라 이 비율을 각 인종 범주의 후보 가중치 합에 적용해 기대 수상 가중치를 구하였다. 예를 들어 아시아계 후보 가중치 합은 84.37이므로, 기대 수상 가중치는 84.37 × (437 ÷ 2,066)으로 계산한 약 17.85였다.

       아시아계의 실제 수상 가중치 합은 16.77로 기대값 17.85보다 낮았다. 다섯 인종 범주의 수상·비수상 가중치를 함께 검정한 결과, χ²(4) = 1.154, 근사 p = 0.886이었다. 근사 p값이 유의수준 0.05보다 높았으므로, 이 자료에서 인종별 수상률에 차이가 있다고 판단할 통계적 근거는 충분하지 않았다. 한 기록의 가중치가 여러 인종 범주에 나뉘고, 같은 아티스트가 여러 작품이나 연도에 반복 등장할 수 있으며, 인종 정보에도 결측이 있으므로 이 결과는 탐색적으로 해석하였다.
        """
    )

# %% 7. 분석 결과 챕터 - 기존 화면과 필터
def show_analysis_results():
    st.title("Racial distribution of Grammy")
    st.caption("2012–2026 그래미 후보·수상 아티스트의 인종별 분포")
    st.markdown(
        "[인종별 분포](#race-distribution) · [레이더 차트](#race-radar) · "
        "[카이제곱 검정](#chi-square) · [상세 분석 및 원자료](#analysis-details)"
    )
    data = load_dashboard_data()
    plot_races = KNOWN_RACES
    with st.sidebar:
        st.divider()
        st.markdown("**분석 필터**")
        kind_label = st.radio("기록 유형", ["후보", "수상"], horizontal=True, key="record_kind")
        year_range = st.slider("기간", YEARS[0], YEARS[-1], (YEARS[0], YEARS[-1]), key="year_range")
        with st.expander("부문·세부 부문"):
            available_groups = ordered_groups(data["group"])
            chosen_groups = st.multiselect(
                "부문", available_groups, key="award_groups", placeholder="전체 부문",
                format_func=lambda group: GROUP_LABELS.get(group, group),
            )
            scoped = data.loc[
                data["group"].isin(chosen_groups or available_groups) & data["year"].between(*year_range)
            ]
            categories = sorted(scoped["category"].unique())
            previous = st.session_state.get("categories", [])
            st.session_state["categories"] = [value for value in previous if value in categories]
            chosen_categories = st.multiselect("세부 부문", categories, key="categories", placeholder="전체 세부 부문")

    if chosen_categories:
        scoped = scoped.loc[scoped["category"].isin(chosen_categories)]
    years = list(range(year_range[0], year_range[1] + 1))
    groups = ordered_groups(scoped["group"])
    group_rank = {group: i for i, group in enumerate(groups)}
    scoped = scoped.sort_values("group", key=lambda values: values.map(group_rank), kind="stable")
    winners = scoped.loc[scoped["winner"].eq(1)]
    if not scoped.empty:
        with st.expander("그래프 관련 사항"):
            st.markdown("""
            - 한 행은 **작품별 아티스트 1건**으로, 같은 아티스트의 다른 작품·부문 기록도 각각 기록합니다. 피쳐링은 이름별로, 그룹 이름은 한 단위로 셉니다.
            - 후보에는 수상 기록이 포함됩니다. **인종별 구성비 = 해당 인종 가중치 합 ÷ 인종 정보가 확인된 전체 기록 수 × 100**입니다.
            - `unknown` 기록은 원자료와 비교표에 포함됩니다. 분포 그래프와 전환율은 인종 정보가 확인된 기록을 사용합니다.
            - **수상전환율 = 수상 가중치 합 ÷ 후보 가중치 합 × 100**입니다. 후보 가중치 합이 0이면 전환율을 0으로 표시합니다.
            - 아시아계/비아시아계 비교는 `asian` 가중치와 `white`, `black`, `latino` 가중치의 합을 비교합니다. 세부 가중치가 없는 `mixed` 기록은 이 비교에서 제외합니다.
            - 연도·세부 부문별 **비교표**는 원본과 같이 `unknown`도 분모에 포함합니다. 따라서 비교표의 `asian_pct`와 분포 그래프의 구성비는 다를 수 있습니다.
            - 연도는 그래미 어워드 연도를 의미합니다.
            """)
    kind = "nominee" if kind_label == "후보" else "winner"

    with st.container(border=True):
        st.header("후보·수상 인종별 분포", anchor="race-distribution", divider="blue")
        if scoped.empty:
            st.warning("선택 범위에 데이터가 없습니다. 기간이나 부문을 다시 선택하세요.")
        else:
            tables = build_tables(scoped, years, RACE_ORDER)
            if kind == "winner" and winners.empty:
                st.info("이 범위에는 수상 기록이 없습니다.")
            render_distribution(tables, kind, plot_races, groups)

    with st.container(border=True):
        render_race_radar(data, kind)
    with st.container(border=True):
        render_chi_square(data)

    st.header("상세 분석 및 원자료", anchor="analysis-details")
    if scoped.empty:
        st.info("기간이나 부문을 변경하면 상세 분석과 원자료를 확인할 수 있습니다.")
    else:
        render_detail_tabs(tables, scoped, plot_races, groups, years)

# %% 8. 분석 결과 - 상세 탭과 다운로드
def render_detail_tabs(tables, scoped, plot_races, groups, years):
    conversion, trend, records = st.tabs(["수상전환율", "각 부문별 추이", "비교표·원자료"])
    with conversion:    
        st.subheader("연도별 수상전환율")
        st.caption("파란 막대는 후보 가중치 합, 연분홍 막대는 수상 가중치 합, 검은 선은 전환율입니다.")
        selected = st.multiselect("전환율에 표시할 분류", plot_races, default=plot_races, key="conversion_races")
        columns = st.columns(2)
        for i, race in enumerate(selected):
            with columns[i % 2]:
                st.markdown(f"**{race}**")
                table = tables["conversion_race_detail"]
                st.altair_chart(conversion_chart(table.loc[table["race_ethnicity"].eq(race)]), width="stretch")
        if not selected:
            st.info("표시할 분류를 선택하세요.")
        st.subheader("아시아계 / 비아시아계 수상전환율")
        for column, (status, title) in zip(st.columns(2), [("asian", "아시아계"), ("non_asian", "비아시아계")]):
            with column:
                st.markdown(f"**{title}**")
                table = tables["conversion_asian_detail"]
                st.altair_chart(conversion_chart(table.loc[table["asian_status"].eq(status)]), width="stretch")
        st.dataframe(tables["conversion_race"], hide_index=True, width="stretch")
        st.dataframe(tables["conversion_asian"], hide_index=True, width="stretch")
    with trend:
        st.subheader("부문별 후보 가중치 합의 연도별 변화")
        st.caption("이 탭은 후보 기록을 사용합니다. 표시할 분류를 줄여도 집계 기준은 바뀌지 않습니다.")
        line_end = st.select_slider("추이 그래프 종료 연도", options=years, value=years[-1], key=f"line_end_{years[0]}_{years[-1]}")
        line_races = st.multiselect("추이에 표시할 분류", plot_races, default=plot_races, key="line_races")
        if not line_races:
            st.info("표시할 분류를 선택하세요.")
        for group in groups if line_races else []:
            table = tables["nominee_year_group"]
            table = table.loc[table["group"].eq(group) & table["year"].le(line_end) & table["race_ethnicity"].isin(line_races)]
            chart = alt.Chart(table).mark_line(point=True).encode(
                x=alt.X("year:O", title="연도", axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("artist_count:Q", title="후보 가중치 합", scale=alt.Scale(zero=True)),
                color=race_color(plot_races), tooltip=["year:O", "race_ethnicity:N",
                                                       alt.Tooltip("artist_count:Q", title="가중치 합", format=",.2f")]
            ).properties(title=group, height=400)
            st.altair_chart(chart, width="stretch")
    with records:
        st.subheader("인종별 비교표")
        comparison_kind = st.radio("비교표 기록", ["후보", "수상"], horizontal=True, key="comparison_kind")
        table = tables["nominee_comparison" if comparison_kind == "후보" else "winner_comparison"]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("total_artists: 각 연도&부문에서의 아티스트 등장 건수")
        st.caption("인종별 열은 가중치 합이며, asian_pct는 asian 가중치 합을 전체 등장 건수로 나눈 비율입니다.")
        st.download_button("비교표 CSV", csv_bytes(table), "grammy_comparison.csv", "text/csv")
        st.subheader("비교표 목록")
        table_name = st.selectbox("표 선택", list(tables), key="table_name")
        st.dataframe(tables[table_name], hide_index=True, width="stretch")
        st.caption(r"""**표 설명**  
        all: 전체 연도 및 부문에서 인종별 가중치 합과 구성비  
        year: 연도별 인종 가중치 합과 구성비  
        group: 부문별 인종 가중치 합과 구성비  
        year_group: 연도·부문별 인종 가중치 합과 구성비  
        comparison: 연도·세부 부문별 인종 가중치 합과 아시아계 구성비  
        conversion_detail: 연도별 후보·수상 가중치 합과 수상전환율  
        conversion: 연도별 각 인종의 수상전환율
        """) 
        st.caption(r"""
        **열 설명**  
        race_ethnicity: 인종
        artist_count: 해당 인종의 가중치 합  
        race_pct: 인종 정보가 확인된 기록 중 해당 인종의 가중 구성비 (artist_count / total_count × 100)  
        asian_pct: 인종 미확인 기록을 포함한 전체 대비 아시아계 가중 구성비 (asian / total_artists × 100)  
        conversion_pct: 수상전환율(%)
        """)
        st.download_button("전체 비교표 ZIP", tables_zip(tables), "grammy_dashboard_tables.zip", "application/zip")
        st.subheader("원자료")
        display_rows = scoped.copy()
        for column in RACE_WEIGHTS + ["group_asian_status"]:
            if column in display_rows:
                display_rows[column] = display_rows[column].astype("string")
        st.dataframe(display_rows, hide_index=True, width="stretch")
        st.caption(r"""
                **열 설명**  
                year: 그래미 각 시상 연도  
                group: 그래미 부문  
                category: 그래미 세부 부문  
                title: 작품명(Best New Artist의 경우에는 작품명 존재하지 않음)  
                white, black, latino, asian: 통합 파일의 원본 가중치  
                weight_white, weight_black, weight_latino, weight_asian, weight_mixed, weight_unknown: 분석에 실제 적용된 가중치  
                group_asian_status: 그룹인 경우, 해당 그룹 아시아인 포함 여부(1로 표시)
                """)
        st.download_button("선택 범위 원자료 CSV", csv_bytes(scoped), "grammy_filtered_artists.csv", "text/csv")


# %% 인종별 부문 구성비 레이더 차트
def radar_axes():
    return pd.DataFrame([
        {"group": group, "axis_label": label, "vertex": i,
         "x": sin(2 * pi * i / len(GROUP_LABELS)), "y": cos(2 * pi * i / len(GROUP_LABELS))}
        for i, (group, label) in enumerate(GROUP_LABELS.items())
    ])


def radar_chart(table, axes, color):
    scale = alt.Scale(domain=[-1.55, 1.55], nice=False)
    x = alt.X("x:Q", scale=scale, axis=None)
    y = alt.Y("y:Q", scale=scale, axis=None)
    order = alt.Order("vertex:Q")
    levels = [20, 40, 60, 80, 100]
    rings = pd.concat(
        [axes.assign(x=axes["x"] * pct / 100, y=axes["y"] * pct / 100, ring=pct) for pct in levels],
        ignore_index=True,
    )
    grid = alt.Chart(rings).mark_line(interpolate="linear-closed", color="#CFD6DF").encode(
        x=x, y=y, order=order, detail="ring:N"
    )
    spokes = alt.Chart(axes.assign(center_x=0, center_y=0)).mark_rule(color="#DCE2E9").encode(
        x=x, y=y, x2="center_x", y2="center_y"
    )
    ticks = pd.DataFrame({"x": 0.045, "y": [pct / 100 - 0.032 for pct in levels],
                          "label": [f"{pct}%" for pct in levels]})
    tick_labels = alt.Chart(ticks).mark_text(align="left", color="#637181", fontSize=10).encode(
        x=x, y=y, text="label:N"
    )
    tooltip = [
        alt.Tooltip("group:N", title="부문"),
        alt.Tooltip("race_pct:Q", title="구성비 (%)", format=".2f"),
        alt.Tooltip("artist_count:Q", title="해당 인종 가중치 합", format=",.2f"),
        alt.Tooltip("total_count:Q", title="인종 분류 확인 건수", format=",d"),
    ]
    labels = alt.Chart(table.assign(x=table["x"] * 1.24, y=table["y"] * 1.15)).mark_text(
        fontSize=11, color="#526277"
    ).encode(x=x, y=y, text="axis_label:N", tooltip=tooltip)
    points = table.loc[table["race_pct"].notna()]
    values = alt.Chart(points.assign(
        x=points["x"] * points["race_pct"] / 100, y=points["y"] * points["race_pct"] / 100
    )).encode(x=x, y=y)
    markers = values.mark_circle(size=36, color=color, opacity=1).encode(tooltip=tooltip)
    layers = [spokes, grid]
    if len(points) == len(axes):
        polygon = values.mark_line(
            interpolate="linear-closed", stroke=color, strokeWidth=2, fill=color, fillOpacity=0.27
        ).encode(order=order)
        layers.append(polygon)
    return alt.layer(*layers, tick_labels, labels, markers).properties(
        width=324, height=324
    ).configure_view(stroke=None)


def render_race_radar(data, kind):
    label = "후보" if kind == "nominee" else "수상"
    st.header("인종별 부문 구성비 레이더 차트", anchor="race-radar", divider="green")
    st.caption(f"{YEARS[0]}–{YEARS[-1]}년 9개 부문 전체 · {label} 구성비")
    rows = data if kind == "nominee" else data.loc[data["winner"].eq(1)]
    axes = radar_axes()
    group_index = pd.Index(axes["group"], name="group")
    shares = distribution_table(rows, ["group"], KNOWN_RACES, group_index)
    columns = st.columns(2)
    for i, (race, color) in enumerate(zip(KNOWN_RACES, PALETTE)):
        table = axes.merge(shares.loc[shares["race_ethnicity"].eq(race)], on="group")
        with columns[i % 2], st.container(border=True):
            st.markdown(f"**{race}**")
            st.altair_chart(radar_chart(table, axes, color), width="content")
            missing = table.loc[table["race_pct"].isna(), "axis_label"].tolist()
            if missing:
                st.caption(f"인종 분류가 확인된 {label} 기록이 없는 부문 · {', '.join(missing)}")

    for race in ("asian", "white", "black"):
        highest = shares.loc[shares["race_ethnicity"].eq(race) & shares["artist_count"].gt(0)].nlargest(2, "race_pct")
        if not highest.empty:
            categories = ", ".join(f"{GROUP_LABELS[row.group]} ({row.race_pct:.1f}%)" for row in highest.itertuples())
            st.markdown(f"- **{race}** {label} 구성비 상위 부문 · {categories}")

# %% 9. 피어슨 카이제곱 독립성 검정
AWARD_LABELS = {0: "비수상", 1: "수상"}


def weighted_chi_square(rows):
    columns = [WEIGHT_COLUMNS[race] for race in KNOWN_RACES]
    observed = rows.groupby("winner")[columns].sum().reindex(AWARD_LABELS, fill_value=0).T
    observed.index = KNOWN_RACES
    row_totals = observed.sum(axis=1)
    column_totals = observed.sum(axis=0)
    if row_totals.le(0).any() or column_totals.le(0).any():
        raise ValueError("5개 인종 범주와 두 수상 여부 범주에 양수 가중치가 있어야 검정할 수 있습니다.")

    total = row_totals.sum()
    expected = pd.DataFrame({outcome: row_totals * count / total for outcome, count in column_totals.items()})
    statistic = float(((observed - expected).pow(2) / expected).to_numpy().sum())
    # 이 5×2 교차표의 자유도는 4이며, χ²(4)의 상측 확률은 exp(-x/2) × (1 + x/2)입니다.
    half_statistic = statistic / 2
    p_value = exp(-half_statistic) * (1 + half_statistic)
    return observed, expected, statistic, p_value


def chi_square_cells(observed, expected):
    row_totals = observed.sum(axis=1)
    total = row_totals.sum()
    residuals = ((observed - expected) / expected.where(expected > 1e-12).pow(0.5)).fillna(0)

    cells = []
    right_edges = row_totals.cumsum() / total
    for race, counts in observed.iterrows():
        right = right_edges[race]
        left = right - row_totals[race] / total
        loss_share = counts[0] / row_totals[race]
        for outcome, count in counts.items():
            cells.append({
                "race_ethnicity": race,
                "outcome": AWARD_LABELS[outcome],
                "observed": count,
                "expected": expected.loc[race, outcome],
                "residual": residuals.loc[race, outcome],
                "group_share": row_totals[race] / total,
                "outcome_share": count / row_totals[race],
                "left": left,
                "right": right,
                "bottom": loss_share if outcome == 1 else 0,
                "top": 1 if outcome == 1 else loss_share,
            })
    return residuals, pd.DataFrame(cells)


def chi_square_heatmap(cells):
    limit = max(1.0, float(cells["residual"].abs().max()))
    base = alt.Chart(cells).encode(
        x=alt.X("outcome:N", sort=list(AWARD_LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("race_ethnicity:N", sort=KNOWN_RACES, title="인종 범주"),
    )
    tiles = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(
            "residual:Q", title="표준화 잔차",
            scale=alt.Scale(domain=[-limit, 0, limit], range=["#305A92", "#F7F8FA", "#A64039"]),
            legend=alt.Legend(orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("race_ethnicity:N", title="인종 범주"),
            alt.Tooltip("outcome:N", title="수상 여부"),
            alt.Tooltip("observed:Q", title="관측 가중치 합", format=",.2f"),
            alt.Tooltip("expected:Q", title="기대 가중치 합", format=",.2f"),
            alt.Tooltip("residual:Q", title="표준화 잔차", format="+.2f"),
        ],
    )
    values = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text=alt.Text("residual:Q", format="+.2f"),
        color=alt.condition(f"abs(datum.residual) > {limit * 0.65}",
                            alt.value("white"), alt.value("#253040")),
    )
    return (tiles + values).properties(height=275)


def chi_square_mosaic(cells):
    # 행 사이에 간격을 두어 등장 건수가 작은 범주의 이름도 읽을 수 있게 합니다.
    gap = 0.024
    race_order = {race: i for i, race in enumerate(cells["race_ethnicity"].unique())}
    usable_height = 1 - gap * (len(race_order) - 1)
    offset = cells["race_ethnicity"].map(race_order) * gap
    blocks = cells.assign(
        race_bottom=1 - cells["right"] * usable_height - offset,
        race_top=1 - cells["left"] * usable_height - offset,
    )
    groups = blocks.loc[blocks["outcome"].eq(AWARD_LABELS[0])]
    tick_positions = ((groups["race_bottom"] + groups["race_top"]) / 2).tolist()
    tick_labels = "".join(
        f"datum.value > {row.race_bottom:.15g} ? '{row.race_ethnicity}' : "
        for row in groups.itertuples(index=False)
    ) + "''"
    return alt.Chart(blocks).mark_rect(stroke="white", strokeWidth=1).encode(
        x=alt.X(
            "bottom:Q", title="인종 범주 내 수상·비수상 비율",
            scale=alt.Scale(domain=[0, 1], nice=False),
            axis=alt.Axis(format=".0%", tickCount=5, grid=False),
        ),
        x2="top",
        y=alt.Y(
            "race_bottom:Q", title="인종 범주",
            scale=alt.Scale(domain=[0, 1], nice=False),
            axis=alt.Axis(
                values=tick_positions, labelExpr=tick_labels, labelOverlap=False,
                labelFontSize=13, labelPadding=10, grid=False, ticks=False,
            ),
        ),
        y2="race_top",
        color=alt.Color(
            "outcome:N", title="수상 여부",
            scale=alt.Scale(domain=list(AWARD_LABELS.values()), range=["#BFCEE0", "#315989"]),
            legend=alt.Legend(orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("race_ethnicity:N", title="인종 범주"),
            alt.Tooltip("outcome:N", title="수상 여부"),
            alt.Tooltip("observed:Q", title="관측 가중치 합", format=",.2f"),
            alt.Tooltip("group_share:Q", title="전체에서 이 인종 범주 비중", format=".1%"),
            alt.Tooltip("outcome_share:Q", title="이 인종 범주 내 비중", format=".1%"),
        ],
    ).properties(height=390)


def render_chi_square(rows):
    st.header("카이제곱 독립성 검정", anchor="chi-square", divider="orange")
    n = int(rows[WEIGHT_COLUMNS["unknown"]].eq(0).sum())
    st.caption(
        f"{YEARS[0]}–{YEARS[-1]}년 {rows['group'].nunique()}개 부문 전체 · "
        f"분석 {n:,}건 · 인종 분류 미확인으로 제외 {len(rows) - n:,}건"
    )
    try:
        observed, expected, statistic, p_value = weighted_chi_square(rows)
    except ValueError as error:
        st.warning(str(error))
        return

    residuals, cells = chi_square_cells(observed, expected)
    statistics = st.columns(3)
    statistics[0].metric("χ² 통계량", f"{statistic:.3f}", border=True)
    statistics[1].metric("자유도", "4", border=True)
    statistics[2].metric("p값", f"{p_value:.4f}", border=True)
    # st.caption(
    #     "교차표의 각 셀에는 인종 가중치 합이 들어갑니다. 한 기록이 여러 범주에 기여하고 같은 작품의 참여자들이 수상 여부를 공유하므로, "
    #     "카이제곱 분포로 계산한 p값은 탐색적 참고값입니다."
    # )
    st.write(
        f"아시아계 수상 가중치 합은 관측 {observed.loc['asian', 1]:,.2f}, "
        f"독립 가정하의 기대 {expected.loc['asian', 1]:,.2f}이며, "
        f"수상 셀의 표준화 잔차는 {residuals.loc['asian', 1]:+.2f}이다."
    )

    observed_column, expected_column = st.columns(2)
    with observed_column:
        st.subheader("관측 가중치 합")
        st.dataframe(observed.rename(columns=AWARD_LABELS).rename_axis("인종 범주").round(2), width="stretch")
    with expected_column:
        st.subheader("기대 가중치 합")
        st.dataframe(expected.rename(columns=AWARD_LABELS).rename_axis("인종 범주").round(2), width="stretch")

    st.subheader("표준화 잔차 히트맵")
    st.altair_chart(chi_square_heatmap(cells), width="stretch")

    st.subheader("모자이크 플롯")
    st.altair_chart(chi_square_mosaic(cells), width="stretch")
    if p_value > 0.05:
        st.info("p값이 0.05보다 높아, 이 가중 교차표에서 인종별 수상률 차이를 판단할 통계적 근거는 충분하지 않다.")
    else:
        st.info("근사 p값이 0.05 이하로 나타났다. 가중치 배분과 기록 간 의존성을 고려해 탐색적 결과로 해석한다.")


# %% 10. 주요 내용 정리
def show_summary():
    st.title("주요 내용 정리")
    st.caption("데이터 분석 주요 결과의 내용을 정리하면 아래와 같다.")
    st.image(
        str(BASE_DIR / "photo_2.avif"),
        caption=(
            "출처: Grammys 홈페이지([https://www.grammy.com/news/2027-grammys-full-nominations-full-winners-nominees-list/]"
            "(https://www.grammy.com/news/2027-grammys-full-nominations-full-winners-nominees-list/))"
        ),
        width=700,
    )
    st.markdown(
        """
        본 분석에서는 2012년부터 2026년까지 그래미 어워즈에 노미네이트된 아티스트의 인종별 분포를 확인하고 시각화하였다.

        인종별 분포를 살펴보면, 전체 후보 구성비의 대다수가 black, white이었고, asian은 5% 이하로, 그동안 아시안이 그래미 노미네이트와 수상에 있어 매우 적은 비율을 차지하고 있었다는 것을 알 수 있다.

        각 인종이 어떤 부문에서 강점을 드러내는지 알아보기 위해, 레이더 차트로 인종별 부문 구성비를 확인하였다.
        그 결과 Asian은 Latin·Global과 Children’s·Media에서 후보 구성비가 상대적으로 높게 나타났다. 다만, 모수가 크지 않고 구성비의 차이가 매우 크지 않아 탐색적으로 살펴보아야 한다.

        그래미의 후보로 오른 아티스트 중에서, 그들의 인종과 수상 여부가 관련되어 있는지 살펴보기 위해 카이제곱 독립성 검정을 수행하였다.
        귀무가설은 인종 범주와 수상 여부가 독립이라는 것이다.
        그러나 다섯 인종 범주의 수상·비수상 기록을 함께 검정한 결과, χ²(4) = 1.154, p = 0.886이었다. p값이 유의수준 0.05보다 높았으므로, 이 자료에서 인종별 수상률에 차이가 있다고 판단할 통계적 근거는 충분하지 않았다.

        위 내용을 종합하면 다음과 같이 설명할 수 있다.

        2012년부터 2026년까지, 그래미에서 아시안은 크게 활약하지 못하고 있다. 후보로 선정되는 건수도 적고, 그렇기에 수상이 되는 경우도 많이 없다. 특히 주요 부문인 General 부문에서 수상한 아시아계는 Olivia Rodrigo 한 명으로, General 부문에 아시안이 접근하기 어려워 보인다.

        카이제곱 검정 결과, 귀무가설을 기각하지 못해 후보에서 수상으로 이어지는 과정에서는 인종 변수가 유의미한 차이를 만들어내지 않았다. 따라서, 그래미에서 아시아인에 대한, 또는 다른 인종에 대한 차별을 하는지 알아보기 위해서는 후보에서 수상으로 이어지는 과정보다는 후보가 어떻게 선정되는지를 들여다보아야 한다.

        2027년 신설된 '베스트 아시안 팝 뮤직 퍼포먼스(Best Asian Pop Music Performance)' 부문에는 케이팝 아이돌 2팀을 포함해 총 6곡이 후보에 올랐다.
        해당 부문에 노미네이트 되지는 않았지만, 올해의 레코드(Record of the Year)와 베스트 팝 듀오/그룹 퍼포먼스(Best Pop Duo/Group Performance)에 블랙핑크 제니가 호주 뮤지션과 협업했던 곡인 'Dracula'로 노미네이트 되었다.
        아시아에서 주로 활동하는 아시아인 아티스트가 주요 부문에 노미네이트되었고, 아시안 팝 부문 개설을 통해 많은 아시아계 아티스트가 그래미 후보에 이름을 올릴 수 있게 되었다.

        그러나 이를 곧장 그래미 내 아시아인에 대한 차별이 해소되었다는 의미로 해석하기는 어렵다.
        앞서 레이더 차트에서 확인했듯 각 인종별로 두드러지는 강점 부문이 뚜렷하게 나뉘었으며, 소수인종인 라티노(Latino)와 아시안(Asian)은 Latin·Global 부문에만 편중되었을 뿐 주요 부문에서는 여전히 약세를 보이고 있기 때문이다.
        따라서 아시안 팝 부문 개설 이후 그래미의 후보 선정 및 수상 기록을 지속적으로 추적하며 인종별 구성이 어떻게 변화하는지 면밀히 살펴볼 필요가 있다.

        본 분석의 한계점은 다음과 같다.

        - 추가로 분석한 5개의 부문에서 아티스트의 인종 정보가 불완전하다.
        - 아시아인에 대한 차별이 존재하는지 살펴보고자 하였으나, 아시아인의 모수가 굉장히 적어 유의미한 탐색이 어려웠다.
        """
    )


# %% 11. 앱 시작과 챕터 이동
# [챕터 구성] 챕터를 추가하거나 순서를 바꾸려면 아래 목록과 if문을 수정하세요.
def main():
    st.set_page_config(page_title="Racial distribution of Grammy", page_icon="🏆", layout="wide")

    with st.sidebar:
        st.markdown("### 2026-2 계산사회과학 입문 기말 프로젝트")
        st.caption("2024-13880 이원재")
        chapter = st.radio(
            "목차",
            ["1. 연구질문", "2. 데이터 수집", "3. 데이터 분석", "4. 분석 결과", "5. 주요 내용 정리"],
            index=3,
            key="chapter",
        )

    if chapter == "1. 연구질문":
        show_research_question()
    elif chapter == "2. 데이터 수집":
        show_data_collection()
    elif chapter == "3. 데이터 분석":
        show_data_analysis()
    elif chapter == "4. 분석 결과":
        show_analysis_results()
    elif chapter == "5. 주요 내용 정리":
        show_summary()
    with st.sidebar:
        st.divider()
        with st.expander("AI 활용 내역"):
            st.caption("웹스크래핑, 데이터 분석 및 시각화, 대시보드 구성에 ChatGPT를 일부 활용하였습니다.")


if __name__ == "__main__":
    main()

