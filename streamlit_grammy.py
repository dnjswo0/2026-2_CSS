# %% 1. 데이터 불러오기
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile

import altair as alt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
RACE_ORDER = ["white", "black", "latino", "asian", "mixed", "unknown"]
SUB_GROUPS = ["General", "Pop&Dance/Electronic"]
PALETTE = ["#6F92B9", "#CC8C72", "#C4AD59", "#56A99B", "#AC90B8", "#879399"]


@st.cache_data(show_spinner="통합 데이터를 불러오는 중입니다.")
def load_data(path, modified_ns):
    # 수정 시각을 캐시 키에 넣어 엑셀을 수정하면 다시 읽습니다.
    rows = pd.read_excel(path, sheet_name="Analysis", keep_default_na=False)
    required = {"entry_id", "year", "group", "category", "title", "winner",
                "artist_name", "race_ethnicity"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"integrated.xlsx에 필요한 열이 없습니다: {', '.join(sorted(missing))}")
    rows["year"] = pd.to_numeric(rows["year"], errors="raise")
    if rows["year"].isna().any() or rows["year"].mod(1).ne(0).any():
        raise ValueError("year에는 정수 연도만 있어야 합니다.")
    rows["year"] = rows["year"].astype(int)
    rows["winner"] = pd.to_numeric(rows["winner"], errors="raise")
    if not rows["winner"].isin([0, 1]).all():
        raise ValueError("winner에는 후보 0, 수상 1만 있어야 합니다.")
    rows["winner"] = rows["winner"].astype(int)
    rows["race_ethnicity"] = (rows["race_ethnicity"].fillna("").str.strip()
                              .str.lower().replace("", "unknown"))
    rows = rows.loc[rows["year"].between(2012, 2026)].copy()
    if rows.empty:
        raise ValueError("2012~2026년 분석 데이터가 없습니다.")
    return rows

# %% 2. 원본 노트북의 집계 기준을 함수로 정리
# [그룹 인종 수정] Sub 전용 함수: 복사본만 재분류하여 Main/캐시 원자료를 유지합니다.
def apply_sub_group_race(rows):
    sub_rows = rows.copy()
    # [그룹 인종 수정] 기존 분류를 보관하여 변경 전후를 점검할 수 있게 합니다.
    sub_rows["race_ethnicity_original"] = sub_rows["race_ethnicity"]
    # [그룹 인종 수정] 숫자/문자열 1 모두 아시아계 구성원 포함 그룹으로 처리합니다.
    asian_group_mask = pd.to_numeric(
        sub_rows["group_asian_status"], errors="coerce"
    ).eq(1)
    sub_rows.loc[asian_group_mask, "race_ethnicity"] = "asian"
    return sub_rows


def main_table(rows, keys, races, key_index):
    """unknown을 제외한 아티스트 수와 구성비. 관측 없는 조합은 건수 0, 비율 NaN."""
    known = rows.loc[rows["race_ethnicity"].ne("unknown")]
    counts = (known.groupby(keys + ["race_ethnicity"]).size().unstack(fill_value=0)
              .reindex(index=key_index, columns=races, fill_value=0).fillna(0))
    table = counts.rename_axis(columns="race_ethnicity").stack().rename("artist_count").reset_index()
    table["artist_count"] = table["artist_count"].astype(int)
    table["total_count"] = table.groupby(keys)["artist_count"].transform("sum")
    table["race_pct"] = (table["artist_count"] / table["total_count"].replace(0, float("nan")) * 100).round(3)
    return table


def comparison(rows, category_index, races):
    """비교표의 전체 건수와 asian_pct 분모에는 unknown도 포함합니다."""
    totals = rows.groupby(["year", "group", "category"]).size().reindex(category_index, fill_value=0)
    counts = (rows.groupby(["year", "group", "category", "race_ethnicity"]).size()
              .unstack(fill_value=0).reindex(index=category_index, columns=races, fill_value=0).fillna(0))
    counts = counts.astype(int)
    counts.insert(0, "total_artists", totals)
    counts["asian_pct"] = (counts["asian"] / totals.replace(0, float("nan")) * 100).round(2)
    return counts.reset_index()


def conversion_table(rows, column, labels, years):
    pairs = pd.MultiIndex.from_product([years, labels], names=["year", column])
    table = (rows.groupby(["year", column])["winner"].agg(["size", "sum"])
             .reindex(pairs, fill_value=0).rename(columns={"size": "nominees", "sum": "winners"}))
    table["conversion_pct"] = (table["winners"] / table["nominees"].replace(0, float("nan")) * 100).round(2).fillna(0)
    return table.reset_index()


def build_tables(rows, years, races):
    rows = rows.assign(period=f"{years[0]}-{years[-1]}")
    winners = rows.loc[rows["winner"].eq(1)]
    known_races = [race for race in races if race != "unknown"]
    tables = {}
    for suffix, keys in [("all", ["period"]), ("year", ["year"]),
                         ("group", ["group"]), ("year_group", ["year", "group"])]:
        if suffix == "year":
            index = pd.Index(years, name="year")
        elif suffix == "year_group":
            index = pd.MultiIndex.from_product([years, sorted(rows["group"].unique())], names=keys)
        else:
            index = rows.groupby(keys).size().index
        for kind, source in [("nominee", rows), ("winner", winners)]:
            tables[f"{kind}_{suffix}"] = main_table(source, keys, known_races, index)
    index = rows.groupby(["year", "group", "category"]).size().index
    tables["nominee_comparison"] = comparison(rows, index, races)
    tables["winner_comparison"] = comparison(winners, index, races)
    tables["conversion_race_detail"] = conversion_table(rows, "race_ethnicity", known_races, years)
    binary = rows.loc[rows["race_ethnicity"].ne("unknown")].copy()
    binary["asian_status"] = binary["race_ethnicity"].map(lambda race: "asian" if race == "asian" else "non_asian")
    tables["conversion_asian_detail"] = conversion_table(binary, "asian_status", ["asian", "non_asian"], years)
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

# [그룹 인종 수정] 앱 코드가 한 파일에 모이도록 출력 파일명을 통일합니다.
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
                 alt.Tooltip("artist_count:Q", title="아티스트 수", format=","),
                 alt.Tooltip("total_count:Q", title="분모 건수", format=","),
                 alt.Tooltip("race_pct:Q", title="구성비 (%)", format=".3f")])
    if yearly:
        base = base.encode(xOffset=alt.XOffset("race_ethnicity:N", sort=races),
                           tooltip=[alt.Tooltip("year:O", title="연도"),
                                    alt.Tooltip("race_ethnicity:N", title="분류"),
                                    alt.Tooltip("artist_count:Q", title="아티스트 수"),
                                    alt.Tooltip("total_count:Q", title="분모 건수"),
                                    alt.Tooltip("race_pct:Q", title="구성비 (%)", format=".3f")])
    return base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).properties(height=340)


def conversion_chart(table):
    bars_data = table.melt(id_vars=["year"], value_vars=["nominees", "winners"],
                           var_name="kind", value_name="artist_count")
    bars = alt.Chart(bars_data).mark_bar().encode(
        x=alt.X("year:O", title="연도", axis=alt.Axis(labelAngle=-45)),
        xOffset=alt.XOffset("kind:N", sort=["nominees", "winners"]),
        y=alt.Y("artist_count:Q", title="아티스트 수"),
        color=alt.Color("kind:N", title="아티스트 수", scale=alt.Scale(
            domain=["nominees", "winners"], range=["#A3CBF3", "#F7CDC1"]),
            legend=alt.Legend(orient="bottom")),
        tooltip=["year:O", "kind:N", "artist_count:Q"])
    line = alt.Chart(table).mark_line(color="#303946", point=True).encode(
        x=alt.X("year:O", title="연도"),
        y=alt.Y("conversion_pct:Q", title="수상전환율 (%)", axis=alt.Axis(orient="right"), scale=alt.Scale(domain=[0, 100])),
        tooltip=["year:O", "nominees:Q", "winners:Q", alt.Tooltip("conversion_pct:Q", format=".2f")])
    return alt.layer(bars, line).resolve_scale(y="independent").properties(height=300)


def render_distribution(tables, kind, races, groups):
    label = "후보" if kind == "nominee" else "수상"
    st.subheader(f"전체 {label} 구성비")
    st.altair_chart(distribution_chart(tables[f"{kind}_all"], "race_ethnicity", races), width="stretch")
    st.subheader(f"연도별 {label} 구성비")
    st.altair_chart(distribution_chart(tables[f"{kind}_year"], "year", races, yearly=True), width="stretch")
    st.subheader(f"부문별 {label} 구성비")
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
                tooltip=["race_ethnicity:N", "artist_count:Q", "total_count:Q",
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
    st.title("데이터 수집")
    st.subheader("1. Grammy Winners and Nominees")
    st.markdown(
        r"""
        최근 15년간(2012\~2026) **Grammy Winners and Nominees** 기록을 분석 대상으로 하였다.

        분석 기간을 2012년부터 2026으로 한정한 이유는, 그래미가 2012년 어워즈부터 모든 장르와 분야에 걸쳐 그래미 부문을 재편했기 때문이다. 그래미의 announcement에 따르면, 2012년 제 54회 그래미 어워즈에서 시상하는 부문은 기존 109개에서 78개로 조정하였고, 성별 구분을 폐지하였으며, 각 부문이 성립되기 위한 최소 출품작(아티스트 기준) 요건이 기존 25개에서 40개로 상향 조정되었다.

        _(관련 링크: [THE RECORDING ACADEMY® CONTINUES EVOLUTION OF GRAMMY® AWARDS PROCESS \| Grammy](https://www.grammy.com/news/recording-academy-continues-evolution-grammy-awards-process/))_


        분석 대상은 아래와 같은 기준에 따라 선정하였다.

        - 2012\~2026년 그래미 어워즈에서 다루었던 부문  
        (따라서 2013년 이후에 신설된 부문 혹은 2012\~2026년 사이 결측치가 있는 부문은 분석에서 제외하였다.)
        - 아티스트/퍼포머에게 수상하는 부문  
        (예시로, General 부문 중 Song of the Year는 songwriter에게 수상하는 부문으로, 분석에서 제외하였다.)
        - General, Pop & Dance/Electronic, Rock, Metal & Alternative, R&B, Rap & Spoken Word Poetry, Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater, Country & American Roots, Gospel & Contemporary Christian, Latin, Global, Reggae & New Age, Ambient or Chant, Children's, Comedy, Audio Books, Visual Media & Music Video/Film, 총 9개 부문에 해당하면서 위 조건을 만족하는 부문  
        (Package, Notes & Historical, Production, Engineering, Composition & Arrangement, Classical은 분석에서 제외하였다.)


        그래미 전체 부문과 본 분석의 대상이 되는 부문은 아래와 같다.
        """
    )

    # 한 줄이 노션 표의 한 행입니다. O는 분석 대상으로 표시된 부문입니다.
    category_rows = [
        ["General","Record of the Year","O"],
        ["General","Album of the Year","O"],
        ["General","Song of the Year",""],
        ["General","Best New Artist","O"],
        ["General","Producer of the Year, Non-Classical",""],
        ["General","Songwriter of the Year, Non-Classical",""],
        ["Pop & Dance/Electronic","Best Pop Solo Performance","O"],
        ["Pop & Dance/Electronic","Best Pop Duo/Group Performance","O"],
        ["Pop & Dance/Electronic","Best Pop Vocal Album","O"],
        ["Pop & Dance/Electronic","Best Dance/Electronic Recording",""],
        ["Pop & Dance/Electronic","Best Dance Pop Recording",""],
        ["Pop & Dance/Electronic","Best Dance/Electronic Album",""],
        ["Pop & Dance/Electronic","Best Remixed Recording, Non-Classical",""],
        ["Rock, Metal & Alternative","Best Rock Performance","O"],
        ["Rock, Metal & Alternative","Best Metal Performance",""],
        ["Rock, Metal & Alternative","Best Rock Song",""],
        ["Rock, Metal & Alternative","Best Rock Album","O"],
        ["Rock, Metal & Alternative","Best Alternative Music Performance","O"],
        ["Rock, Metal & Alternative","Best Alternative Music Album",""],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Solo Performance","O"],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Collaboration or Duo/Group Performance",""],
        ["R&B, Rap & Spoken Word Poetry","Best Traditional R&B Performance","O"],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Song",""],
        ["R&B, Rap & Spoken Word Poetry","Best Progressive R&B Album",""],
        ["R&B, Rap & Spoken Word Poetry","Best R&B Album","O"],
        ["R&B, Rap & Spoken Word Poetry","Best Rap Performance","O"],
        ["R&B, Rap & Spoken Word Poetry","Best Melodic Rap Performance",""],
        ["R&B, Rap & Spoken Word Poetry","Best Rap Song",""],
        ["R&B, Rap & Spoken Word Poetry","Best Rap Album","O"],
        ["R&B, Rap & Spoken Word Poetry","Best Spoken Word Poetry Album",""],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Jazz Performance",""],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Jazz Vocal Album","O"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Jazz Instrumental Album","O"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Large Jazz Ensemble Album","O"],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Latin Jazz Album",""],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Alternative Jazz Album",""],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Traditional Pop Vocal Album",""],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Traditional Pop Vocal Performance",""],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Contemporary Instrumental Album",""],
        ["Jazz, Traditional Pop, Contemporary Instrumental & Musical Theater","Best Musical Theater Album",""],
        ["Country & American Roots","Best Country Solo Performance","O"],
        ["Country & American Roots","Best Country Duo/Group Performance","O"],
        ["Country & American Roots","Best Country Song",""],
        ["Country & American Roots","Best Contemporary Country Album",""],
        ["Country & American Roots","Best Traditional Country Album",""],
        ["Country & American Roots","Best American Roots Performance",""],
        ["Country & American Roots","Best Americana Performance",""],
        ["Country & American Roots","Best American Roots Song",""],
        ["Country & American Roots","Best Americana Album","O"],
        ["Country & American Roots","Best Bluegrass Album","O"],
        ["Country & American Roots","Best Traditional Blues Album",""],
        ["Country & American Roots","Best Contemporary Blues Album",""],
        ["Country & American Roots","Best Contemporary Folk Album","O"],
        ["Country & American Roots","Best Traditional Folk Album",""],
        ["Country & American Roots","Best Regional Roots Music Album","O"],
        ["Gospel & Contemporary Christian","Best Gospel Performance/Song",""],
        ["Gospel & Contemporary Christian","Best Contemporary Christian Music Performance/Song",""],
        ["Gospel & Contemporary Christian","Best Gospel Album","O"],
        ["Gospel & Contemporary Christian","Best Contemporary Christian Music Album","O"],
        ["Gospel & Contemporary Christian","Best Roots Gospel Album",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Latin Song",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Latin Pop Album",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Música Urbana Album",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Latin Rock or Alternative Album",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Música Mexicana Album (including Tejano)",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Tropical Latin Album","O"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Global Music Performance",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best African Music Performance",""],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Global Music Album","O"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best Reggae Album","O"],
        ["Latin, Global, Reggae & New Age, Ambient or Chant","Best New Age, Ambient Or Chant Album",""],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Children's Music Album",""],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Comedy Album","O"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Audio Book, Narration & Storytelling Recording",""],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Compilation Soundtrack for Visual Media","O"],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Score Soundtrack Album for Visual Media",""],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Score Soundtrack for Video Games and Other Interactive Media",""],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Song Written for Visual Media",""],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Music Video",""],
        ["Children's, Comedy, Audio Books, Visual Media & Music Video/Film","Best Music Film",""],
        ["Package, Notes & Historical","Best Album Cover",""],
        ["Package, Notes & Historical","Best Recording Package",""],
        ["Package, Notes & Historical","Best Album Notes",""],
        ["Package, Notes & Historical","Best Historical Album",""],
        ["Production, Engineering, Composition & Arrangement","Best Engineered Album, Non-Classical",""],
        ["Production, Engineering, Composition & Arrangement","Best Engineered Album, Classical",""],
        ["Production, Engineering, Composition & Arrangement","Producer of the Year, Classical",""],
        ["Production, Engineering, Composition & Arrangement","Best Immersive Audio Album",""],
        ["Production, Engineering, Composition & Arrangement","Best Instrumental Composition",""],
        ["Production, Engineering, Composition & Arrangement","Best Arrangement, Instrumental or A Cappella",""],
        ["Production, Engineering, Composition & Arrangement","Best Arrangement, Instruments and Vocals",""],
        ["Classical","Best Orchestral Performance",""],
        ["Classical","Best Opera Recording",""],
        ["Classical","Best Choral Performance",""],
        ["Classical","Best Chamber Music/Small Ensemble Performance",""],
        ["Classical","Best Classical Instrumental Solo",""],
        ["Classical","Best Classical Solo Vocal Album",""],
        ["Classical","Best Classical Compendium",""],
        ["Classical","Best Contemporary Classical Composition",""],
    ]
    category_table = pd.DataFrame(
        category_rows,
        columns=["부문","세부 부문","분석 대상 선정 여부"],
    )
    st.dataframe(category_table, hide_index=True, height=600, width="stretch")
    st.divider()
    st.markdown(
        r"""
        Python에서 Selenium과 BeautifulSoup 라이브러리를 활용해 **Grammy 홈페이지의 “Grammy Award Categories & Fields for Winners and Nominees”의 정보**를 스크래핑하였다.

        **32개의 세부 부문 X 15년치, 총 420개의 웹페이지**에서 시상 연도, 작품명, 아티스트 이름, 크레딧, 솔로 또는 그룹 여부, 수상 여부, 그룹(Field), 카테고리(세부 부문), 해당 작품에 참여한 총 아티스트 수, 각 아티스트별 이름, 지금까지의 수상/후보 이력, 관련 소스 링크 등을 수집하였다.

        데이터 전처리 과정에서 작품에 기록된 아티스트의 이름과 그래미에서 만든 아티스트 링크 속 이름이 같지 않아 수집되지 않은 경우에는 직접 링크를 찾아 기록하였다. 이후에 누락된 데이터가 없는지 검토과정을 거쳤다.

        현재 대시보드에서는 General, Pop & Dance/Electronic, Rock, Metal & Alternative, R&B, Rap & Spoken Word Poetry 네 부문의 분석만을 반영했다.
        """
    )
    st.divider()
    st.subheader("2. 아티스트의 인종 정보")
    st.markdown(
            r"""
            분석을 위해 인종을 **White, Black, Latino, Asian, Mixed** 총 다섯 범주로 구분하였다.  
            (Latino(=Latino + Hispanic))
            아티스트들이 여러 인종/민족적 배경을 가지고 있는 경우가 많았으나, 직관적으로 인식했을 때 White, Black, Latino, Asian 중 어느 범주에 가까운지를 기준으로 삼아 인종을 분류하였다. 위 네 범주로 분류되기 어려운 경우는 Mixed로 구분하였다.

            그룹(밴드 포함)인 경우, 모든 멤버 구성원이 한 인종 범주에 들어가는 경우에는 white, black, latino, asian으로 구분하였고, 멤버 구성원끼리 인종이 다른 경우에는 mixed로 표기하였다. 또한 그룹에 asian이 포함된 경우에는 따로 기록하였다.  
            (이후 Sub 분석에서 asian이 포함된 경우 mixed가 아닌 asian으로 구분되도록 설정하여 asian에 해당하는 아티스트 수를 임의적으로 극대화하였다.)

            현재 대시보드에서는 General, Pop & Dance/Electronic, Rock, Metal & Alternative, R&B, Rap & Spoken Word Poetry 네 부문에서 Nominees & Winners에 오른 **아티스트 총 479명(팀)**에 대해서 구글 검색(위키피디아, 인터뷰 내용, IMDb, EthiniCelebs, 구글 이미지 등..)을 통해 인종 정보를 수집하고 분석을 진행하였다.
            """
        )

# %% 6. 데이터 분석 챕터와 작은 예시
# [챕터 구성] 예시는 Main 기준(2012~2026년, 현재 수집된 네 부문)입니다.
# 실제 집계에는 기존 build_tables()를 그대로 사용합니다.
def load_analysis_examples():
    path = BASE_DIR / "integrated.xlsx"
    if not path.is_file():
        st.error("예시를 표시하려면 앱과 같은 폴더에 integrated.xlsx가 필요합니다.")
        st.stop()
    try:
        data = load_data(str(path), path.stat().st_mtime_ns)
    except (OSError, ImportError, ValueError, KeyError) as error:
        st.error(f"예시 데이터를 읽지 못했습니다: {error}")
        st.stop()
    races = RACE_ORDER + sorted(set(data["race_ethnicity"]) - set(RACE_ORDER))
    plot_races = [race for race in races if race != "unknown"]
    years = list(range(2012, 2027))
    tables = build_tables(data, years, races)
    return tables, plot_races


def show_small_example(chart, label):
    # 왼쪽 열에 높이 240px의 작은 그래프를 표시합니다.
    chart_column, empty_column = st.columns([3, 1])
    with chart_column:
        st.caption(label)
        st.altair_chart(chart.properties(height=250), width="stretch")
    st.caption("자세한 그래프는 왼쪽의 '분석 결과' 챕터에서 확인 가능")


def make_group_example(table, plot_races):
    # 예시로 General 부문의 원그래프 하나만 표시합니다.
    example = table.loc[table["group"].eq("General") & table["artist_count"].gt(0)]
    return alt.Chart(example).mark_arc(innerRadius=55).encode(
        theta=alt.Theta("artist_count:Q"),
        color=race_color(plot_races),
        tooltip=["race_ethnicity:N", "artist_count:Q", "total_count:Q",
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
        각 연도별&부문별로 인종별 후보/수상 아티스트 수, 그리고 아시아계 아티스트의 비율이 어떻게 나타나는지 나타내었다.

        아티스트 수는 정확히는 아티스트 등장 건수로, 만약 같은 연도 같은 부문에서 한 아티스트가 두 작품 이상에 등재되었다면 아티스트 등장 건수가 2 이상인 것으로 처리하였다.   
        이는 아티스트의 성과를 축소시키지 않기 위함이다.
        """
    )

    # 노션 요청: 2026년 후보 비교표 하나를 삽입합니다.
    tables, plot_races = load_analysis_examples()
    st.caption("예시: 2026년 Main 후보 비교표")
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
        \frac{\text{수상 아티스트 수(Winners)}}
            {\text{후보 아티스트 수(Nominees)}}
        \times 100
        $$
        """
    )
    st.markdown(
        r"""
        수상전환율은 후보 아티스트 수에서 수상으로 이어지는 비율이 어느정도가 되는지를 측정하는 지표이다.

        **인종별 수상전환율**:  
        각 인종에 따라 모든 연도에서 수상전환율이 어떻게 나타났는지 꺾은선 그래프로 나타내었고, 각 연도에서의 Nominnees와 Winners 수도 막대그래프로 표기하였다.

        **아시아계/비아시아계 수상전환율**:  
        또한 아시아계와 비아시계를 구분하여 아시아계 아티스트와 비아시계의 아티스트 수상전환율이 어떤 차이를 가지고 있는지 시각화하였다.

        - 인종별 수상전환율이 어떻게 나타나는지 알아보기 위해 아래와 같이 시각화하였다.

        **각 연도별 수상전환율(인종별) 변화**
        """
    )

    # 노션 요청: 인종별 수상전환율 예시 하나를 작게 표시합니다.
    # 다른 분류를 보려면 아래 "asian"을 "white", "black" 등으로 바꾸세요.
    example_conversion = tables["conversion_race_detail"]
    example_conversion = example_conversion.loc[example_conversion["race_ethnicity"].eq("asian")]
    show_small_example(conversion_chart(example_conversion), "예시 · Main · asian · 2012–2026년 후보·수상 건수와 수상전환율")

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
        "예시: Main · 2012–2026년 전체 부문 합산 수상 구성비",
    )

    st.markdown(
        r"""
        - **각 연도별 수상 비율(인종별) 변화**
        """
    )

    show_small_example(
        distribution_chart(tables["winner_year"], "year", plot_races, yearly=True),
        "예시: Main · 2012–2026년 연도별 수상 구성비",
    )

    st.markdown(
        r"""
        - **각 부문별 수상 비율(인종별) 구성**
        """
    )

    show_small_example(
        make_group_example(tables["winner_group"], plot_races),
        "예시: Main · General 부문 수상 구성비",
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
        "예시: Main · 2012–2026년 전체 부문 합산 후보 구성비",
    )

    st.markdown(
        r"""
        - **각 연도별 후보 비율(인종별) 변화**
        """
    )

    show_small_example(
        distribution_chart(tables["nominee_year"], "year", plot_races, yearly=True),
        "예시: Main · 2012–2026년 연도별 후보 구성비",
    )

    st.markdown(
        r"""
        - **각 부문별 후보 비율(인종별) 구성**
        """
    )

    show_small_example(
        make_group_example(tables["nominee_group"], plot_races),
        "예시: Main · General 부문 후보 구성비",
    )

# [그룹 인종 수정] 앱 코드가 한 파일에 모이도록 출력 파일명을 통일합니다.
# %% 7. 분석 결과 챕터 - 기존 화면과 필터
def show_analysis_results():
    st.title("Racial distribution of Grammy")
    st.caption("2012–2026 그래미 후보·수상 아티스트의 인종별 분포")
    path = BASE_DIR / "integrated.xlsx"
    if not path.is_file():
        st.error("앱과 같은 폴더에 integrated.xlsx가 필요합니다. grammy_race.ipynb에서 통합 엑셀을 먼저 만드세요.")
        st.stop()
    try:
        data = load_data(str(path), path.stat().st_mtime_ns)
    except (OSError, ImportError, ValueError, KeyError) as error:
        st.error(f"데이터를 읽지 못했습니다: {error}")
        st.info("엑셀의 Analysis 시트와 열 이름을 확인하세요. openpyxl이 없다면 pip install openpyxl을 실행하세요.")
        st.stop()
    races = RACE_ORDER + sorted(set(data["race_ethnicity"]) - set(RACE_ORDER))
    plot_races = [race for race in races if race != "unknown"]
    with st.sidebar:
        st.header("분석 범위")
        scope = st.radio("분석 구분", ["Main", "Sub(General + Pop)"], key="scope")
        available_groups = sorted(data["group"].unique())
        if scope.startswith("Sub"):
            available_groups = [group for group in SUB_GROUPS if group in available_groups]
        groups = st.multiselect("부문", available_groups, default=available_groups, key=f"groups_{scope[:3]}")
        year_range = st.slider("기간", 2012, 2026, (2012, 2026), key="year_range")
        scoped = data.loc[data["group"].isin(groups) & data["year"].between(*year_range)]
        categories = sorted(scoped["category"].unique())
        previous = st.session_state.get("categories", [])
        st.session_state["categories"] = [value for value in previous if value in categories]
        chosen_categories = st.multiselect("세부 부문 (선택하지 않을 시, 전체 부문 표시됨)", categories, key="categories")
        kind_label = st.radio("Winners / Nominees", ["후보(Nominees)", "수상(Winners)"], key="kind")
        st.caption("Main은 4개의 부문을 대상으로, Sub는 2개의 부문을 대상으로 하는 분석입니다. \n또한 Sub에서는 그룹에 아시아인이 한 명이라도 있는 경우 인종 범주는 asian으로 재분류하였습니다.")
    if chosen_categories:
        scoped = scoped.loc[scoped["category"].isin(chosen_categories)]
    if scoped.empty:
        st.warning("선택한 범위에 데이터가 없습니다. 기간이나 부문을 다시 선택하세요.")
        st.stop()
    # [그룹 인종 수정] Sub 선택 시에만 재분류하고 모든 집계·지표보다 먼저 적용합니다.
    if scope.startswith("Sub"):
        if "group_asian_status" not in scoped.columns:
            st.error("Sub 재분류에 필요한 group_asian_status 열이 없습니다. integrated.xlsx를 확인하세요.")
            st.stop()
        scoped = apply_sub_group_race(scoped)

    years = list(range(year_range[0], year_range[1] + 1))
    groups = [group for group in groups if group in scoped["group"].unique()]
    tables = build_tables(scoped, years, races)
    winners = scoped.loc[scoped["winner"].eq(1)]
    known_count = int(scoped["race_ethnicity"].ne("unknown").sum())
    asian_count = int(scoped["race_ethnicity"].eq("asian").sum())
    metrics = st.columns(4)
    metrics[0].metric("후보(Nominees) 아티스트 수", f"{len(scoped):,}")
    metrics[1].metric("수상(Winners) 아티스트 수", f"{len(winners):,}")
    metrics[2].metric("전체 아티스트·팀 수", f"{scoped['artist_name'].nunique():,}")
    metrics[3].metric("아시아계 후보 구성비", f"{asian_count / known_count * 100:.2f}%" if known_count else "집계 불가")
    st.caption(f"{years[0]}–{years[-1]} · {' / '.join(groups)}")
    # [그룹 인종 수정] Main/Sub의 서로 다른 그룹 분류 기준을 안내합니다.
    with st.expander("그래프 관련 사항"):
        st.markdown("""
        - 한 행은 **작품별 아티스트 1건**으로, 같은 아티스트의 다른 작품·부문 기록도 각각 기록합니다. 피쳐링은 이름별로, 그룹 이름은 한 단위로 셉니다.
        - 후보에는 수상 기록이 포함됩니다. '각 인종별 구성비 = 해당 분류 아티스트 수 ÷ 전체 아티스트 수 × 100'입니다.
        - 분포 그래프와 전환율에서 인종 범주가 `unknown`인 경우를 제외합니다. 위의 총 후보·수상 건수와 원자료에는 포함합니다.
        - **수상전환율 = 수상 아티스트 수 ÷ 후보 아티스트 수 × 100**입니다. 후보 0건은 수상전환율이 0인 것으로 표기하였습니다.
        - 아시아계/비아시아계 비교에서는 분석에 사용되는 분류가 `asian`인 기록을 아시아계로 셉니다. Main은 기존 인종 분류를 사용하고, Sub에서는 그룹에 asian이 한 명이라도 포함되어 있는 경우 아시아계로 구분하였습니다.
        - Sub는 아시아계 구성원이 한 명 이상 포함된 그룹(`group_asian_status=1`)을 `asian`으로 재분류합니다. 재분류 후에도 `mixed`로 남는 기록은 비아시아계에 포함합니다. 기존 분류는 `race_ethnicity_original`에서 확인할 수 있습니다.
        - 연도·세부 부문별 **비교표**는 원본과 같이 `unknown`도 분모에 포함합니다. 따라서 비교표의 `asian_pct`와 분포 그래프의 구성비는 다를 수 있습니다.
        - 연도는 그래미 어워드 연도를 의미합니다.
        """)
    kind = "nominee" if kind_label.startswith("후보") else "winner"
    distribution, conversion, trend, records = st.tabs(["후보·수상 인종별 분포", "수상전환율", "각 부문별 추이", "비교표·원자료"])
    with distribution:
        if kind == "winner" and winners.empty:
            st.info("이 범위에는 수상 기록이 없습니다.")
        render_distribution(tables, kind, plot_races, groups)
    render_detail_tabs(tables, scoped, plot_races, groups, years, conversion, trend, records)

# [그룹 인종 수정] 앱 코드가 한 파일에 모이도록 출력 파일명을 통일합니다.
# %% 8. 분석 결과 - 상세 탭과 다운로드
def render_detail_tabs(tables, scoped, plot_races, groups, years, conversion, trend, records):
    with conversion:    
        st.subheader("연도별 수상전환율")
        st.caption("파란 막대: 후보 · 연분홍 막대: 수상 (왼쪽 축) / 검은 선: 전환율 (오른쪽 축)")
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
        st.subheader("부문별 후보 아티스트 수의 연도별 변화")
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
                y=alt.Y("artist_count:Q", title="후보 아티스트 수", scale=alt.Scale(zero=True)),
                color=race_color(plot_races), tooltip=["year:O", "race_ethnicity:N", "artist_count:Q"]
            ).properties(title=group, height=400)
            st.altair_chart(chart, width="stretch")
    with records:
        st.subheader("인종별 비교표")
        comparison_kind = st.radio("비교표 기록", ["후보", "수상"], horizontal=True, key="comparison_kind")
        table = tables["nominee_comparison" if comparison_kind == "후보" else "winner_comparison"]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("total_artists: 각 연도&부문에서의 아티스트 등장 건수")
        st.caption("asian_pct: 아시아계 아티스트 구성비")
        st.download_button("비교표 CSV", csv_bytes(table), "grammy_comparison.csv", "text/csv")
        st.subheader("비교표 목록")
        table_name = st.selectbox("표 선택", list(tables), key="table_name")
        st.dataframe(tables[table_name], hide_index=True, width="stretch")
        st.caption(r"""**표 설명**  
        all: 전체 연도 및 부문에서 인종에 따른 아티스트 수 및 각 인종 아티스트 비율  
        year: 연도별 전체 부문에서 인종에 따른 아티스트 수 및 각 인종 아티스트 비율  
        group: 부문별 전체 연도에서 인종에 따른 아티스트 수 및 각 인종 아티스트 비율  
        year_group: 연도별, 부문별 인종에 따른 아티스트 수 및 각 인종 아티스트 비율  
        comparison: 연도별, 부문별 각 인종별 아티스트 수 및 아시아계 아티스트 비율
        conversion_detail: 연도별 각 인종의 후보/수상자 수와 수상전환율  
        conversion: 연도별 각 인종의 수상전환율
        """) 
        st.caption(r"""
        **열 설명**  
        race_ethnicity: 인종
        race_pct: 각 인종 아티스트 비율 (artist_count / total_count)    
        asian_pct: 아시아계 아티스트 비율 (asian / total_artists)  
        conversion_pct: 수상전환율(%)
        """)
        st.download_button("전체 비교표 ZIP", tables_zip(tables), "grammy_dashboard_tables.zip", "application/zip")
        # [그룹 인종 수정] Sub에서 실제 분류가 바뀐 등장 기록과 기존 분류를 보여줍니다.
        if "race_ethnicity_original" in scoped.columns:
            with st.expander("Sub 그룹 인종 재분류 확인"):
                changes = scoped.loc[
                    scoped["race_ethnicity_original"].ne(scoped["race_ethnicity"]),
                    ["year", "group", "category", "artist_name", "group_asian_status",
                     "race_ethnicity_original", "race_ethnicity"],
                ].copy()
                changes["group_asian_status"] = changes["group_asian_status"].astype("string")
                st.caption(f"현재 선택 범위에서 asian으로 재분류된 등장 기록: {len(changes):,}건")
                st.dataframe(changes, hide_index=True, width="stretch")
        st.subheader("원자료")
        display_rows = scoped.copy()
        if "group_asian_status" in display_rows:
            display_rows["group_asian_status"] = display_rows["group_asian_status"].astype("string")
        st.dataframe(display_rows, hide_index=True, width="stretch")
        st.caption(r"""
                **열 설명**  
                year: 그래미 각 시상 연도  
                group: 그래미 부문  
                category: 그래미 세부 부문  
                title: 작품명(Best New Artist의 경우에는 작품명 존재하지 않음)  
                race_ethnicity: 인종  
                group_asian_status: 그룹인 경우, 해당 그룹 아시아인 포함 여부(1로 표시)
                """)
        st.download_button("선택 범위 원자료 CSV", csv_bytes(scoped), "grammy_filtered_artists.csv", "text/csv")

# %% 9. 앱 시작과 챕터 이동
# [챕터 구성] 챕터를 추가하거나 순서를 바꾸려면 아래 목록과 if문을 수정하세요.
def main():
    st.set_page_config(page_title="Racial distribution of Grammy", page_icon="🏆", layout="wide")

    with st.sidebar:
        st.header("📌Chapter")
        st.subheader("계산사회과학 기말 프로젝트\n2024-13880 이원재")

        chapter = st.radio(
            r"**목차**",
            ["1. 연구질문", "2. 데이터 수집", "3. 데이터 분석", "4. 분석 결과"],
            index=3,
            key="chapter",
        )

        st.caption(r"""[AI 활용 내역]   
        웹스크래핑, 데이터 분석 및 시각화, 대시보드 구성에 있어 ChatGPT를 일부 활용하였습니다.""")



    if chapter == "1. 연구질문":
        show_research_question()
    elif chapter == "2. 데이터 수집":
        show_data_collection()
    elif chapter == "3. 데이터 분석":
        show_data_analysis()
    elif chapter == "4. 분석 결과":
        show_analysis_results()


if __name__ == "__main__":
    main()

