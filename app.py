import streamlit as st
import pandas as pd
import numpy as np
from pyvis.network import Network
import streamlit.components.v1 as components
import tempfile, os
from io import StringIO

st.set_page_config(page_title="Граф государственных органов", layout="wide")

# ── Data ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_excel("all orgs.xlsx")
    df = df[~df["deleted"]].copy()
    df = df[df["path"].str.startswith("77/") | (df["id"] == 77)].copy()
    df["depth"] = df["path"].str.count("/") - 1
    df["name_ru"] = df["name_ru"].fillna("").str.strip()
    junk = {"Удалить", "Удалить1", "удалить", "Тест", "test", "test 0404", "тест 0404", "54", "62"}
    return df[~df["name_ru"].isin(junk)].reset_index(drop=True)

@st.cache_data
def build_lookups(df_json):
    df = pd.read_json(StringIO(df_json), orient="records")
    id_to_name = {int(r["id"]): str(r["name_ru"] or r["id"]) for _, r in df.iterrows()}
    id_to_parent = {}
    for _, r in df.iterrows():
        if pd.notna(r["parent_id"]):
            id_to_parent[int(r["id"])] = int(r["parent_id"])
    id_to_children = {}
    for child, parent in id_to_parent.items():
        id_to_children.setdefault(parent, []).append(child)
    return id_to_name, id_to_parent, id_to_children

# ── Helpers ───────────────────────────────────────────────────────────────────
def shorten(name, n=50):
    name = str(name)
    return name[:n] + "..." if len(name) > n else name

def get_ancestors(node_id, id_to_parent, id_to_name):
    path, current, visited = [], node_id, set()
    while current in id_to_parent and current not in visited:
        visited.add(current)
        parent = id_to_parent[current]
        path.append((parent, str(id_to_name.get(parent, parent))))
        current = parent
    return list(reversed(path))

def navigate_to(nid):
    st.session_state.current_id = nid
    st.rerun()

# ── Graph: ancestor chain + selected org + its direct children ────────────────
def render_graph(center_id, id_to_name, id_to_parent, id_to_children):
    net = Network(height="560px", width="100%", directed=True, bgcolor="#1a1a2e", font_color="white")

    added_nodes, edges = set(), []

    # Ancestor chain — assign levels 0, 1, 2, ...
    ancestors = get_ancestors(center_id, id_to_parent, id_to_name)
    center_level = len(ancestors)

    prev = None
    for level, (anc_id, anc_name) in enumerate(ancestors):
        net.add_node(anc_id, label=shorten(str(anc_name), 30), title=str(anc_name),
                     color="#555f6e", size=18, font={"size": 11},
                     level=level)
        added_nodes.add(anc_id)
        if prev is not None:
            edges.append((prev, anc_id))
        prev = anc_id

    # Selected org at center_level
    center_name = str(id_to_name.get(center_id) or center_id)
    net.add_node(center_id, label=shorten(center_name, 30), title=center_name,
                 color="#e94560", size=28, font={"size": 13, "bold": True},
                 level=center_level)
    added_nodes.add(center_id)
    if ancestors:
        edges.append((ancestors[-1][0], center_id))

    # Direct children at center_level + 1
    for cid in id_to_children.get(center_id, []):
        cname = str(id_to_name.get(cid) or cid)
        has_children = bool(id_to_children.get(cid))
        net.add_node(cid, label=shorten(cname, 30), title=cname,
                     color="#f5a623", size=22 if has_children else 16,
                     font={"size": 11},
                     level=center_level + 1)
        added_nodes.add(cid)
        edges.append((center_id, cid))

    for src, dst in edges:
        if src in added_nodes and dst in added_nodes:
            net.add_edge(src, dst, color="#888e99", arrows="to",
                         smooth={"type": "cubicBezier", "forceDirection": "horizontal"})

    net.set_options("""{
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "LR",
          "sortMethod": "directed",
          "levelSeparation": 280,
          "nodeSpacing": 110,
          "treeSpacing": 180,
          "parentCentralization": true,
          "edgeMinimization": true
        }
      },
      "physics": {"enabled": false},
      "interaction": {"hover": true, "tooltipDelay": 80},
      "edges": {"font": {"size": 0}}
    }""")

    click_js = """
    network.on("click", function(params) {
        if (params.nodes.length > 0) {
            var nodeData = nodes.get(params.nodes[0]);
            var fullName = nodeData.title || nodeData.label || String(params.nodes[0]);
            var ta = document.createElement("textarea");
            ta.value = fullName;
            ta.style.cssText = "position:fixed;top:0;left:0;opacity:0;";
            document.body.appendChild(ta); ta.focus(); ta.select();
            try { document.execCommand('copy'); } catch(e) {}
            document.body.removeChild(ta);
            var t = document.createElement('div');
            t.innerText = '✓ ' + fullName.substring(0, 70) + (fullName.length > 70 ? '...' : '');
            t.style.cssText = 'position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:#27ae60;color:#fff;padding:10px 20px;border-radius:8px;z-index:9999;font-size:13px;max-width:88%;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,0.4);';
            document.body.appendChild(t);
            setTimeout(function(){ t.remove(); }, 2500);
        }
    });
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
        net.save_graph(f.name)
        html = open(f.name, "r", encoding="utf-8").read()
    os.unlink(f.name)
    insert_at = html.rfind("</script>")
    html = html[:insert_at] + click_js + html[insert_at:]
    components.html(html, height=540, scrolling=False)

# ── Semantic search ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Загрузка модели поиска...")
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("intfloat/multilingual-e5-small")

@st.cache_data(show_spinner="Загрузка индекса организаций...")
def load_embeddings():
    emb = np.load("embeddings.npy").astype(np.float32)
    ids = np.load("org_ids.npy")
    return emb, ids

# Map visually-identical Latin chars → Cyrillic so mixed-alphabet queries still match
_LAT_TO_CYR = str.maketrans("aABCcEeHKMOoPpTXxy", "аАВСсЕеНКМОоРрТХху")

def normalize_query(q: str) -> str:
    return q.translate(_LAT_TO_CYR)

def semantic_search(query, embeddings, org_ids, model, top_k=3):
    # e5 models require "query: " prefix for search queries
    q_emb = model.encode(["query: " + query], normalize_embeddings=True)
    sims  = (embeddings @ q_emb.T).squeeze()
    top_i = np.argsort(sims)[::-1][:top_k]
    return [(int(org_ids[i]), float(sims[i])) for i in top_i]

# ── Init session state ────────────────────────────────────────────────────────
if "current_id" not in st.session_state:
    st.session_state.current_id = None

# ── Load ──────────────────────────────────────────────────────────────────────
df = load_data()
id_to_name, id_to_parent, id_to_children = build_lookups(df.to_json(orient="records"))

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Настройки")
    st.metric("Всего организаций", f"{len(df):,}")
    st.metric("Макс. глубина", int(df["depth"].max()))
    st.markdown("---")
    if st.session_state.current_id and st.button("🏠 На главную"):
        st.session_state.current_id = None
        st.rerun()

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("Граф государственных органов Казахстана")

# ── Load embeddings & model ───────────────────────────────────────────────────
embedder   = load_embedder()
emb_matrix, emb_ids = load_embeddings()

# Build id→row-index map for fast lookup
id_to_emb_row = {int(eid): i for i, eid in enumerate(emb_ids)}

# ── Search ────────────────────────────────────────────────────────────────────
sc1, sc2 = st.columns([4, 1])
with sc1:
    query = st.text_input("Поиск организации:", placeholder="Министерство финансов...")
with sc2:
    depth_filter = st.selectbox("Уровень", ["Все"] + [str(i) for i in range(0, 8)])

def show_org_result(nid, score_label=""):
    name = str(id_to_name.get(nid, nid))
    ancestors = get_ancestors(nid, id_to_parent, id_to_name)
    path_str  = " › ".join([shorten(str(n), 30) for _, n in ancestors] + [shorten(name, 30)])
    col_text, col_btn = st.columns([8, 1])
    col_text.markdown(f"**{shorten(name, 80)}**{score_label}  \n`{path_str}`")
    if col_btn.button("→", key=f"res_{nid}_{score_label}"):
        navigate_to(nid)

if query.strip():
    q = normalize_query(query.strip())

    # ── 1. Substring matches ──────────────────────────────────────────────
    mask = df["name_ru"].str.contains(q, case=False, na=False, regex=False)
    if depth_filter != "Все":
        mask &= df["depth"] == int(depth_filter)
    sub_results = df[mask].sort_values("depth")

    # ── 2. Semantic matches ───────────────────────────────────────────────
    sem_hits = semantic_search(q, emb_matrix, emb_ids, embedder, top_k=5)
    sem_ids  = {nid for nid, _ in sem_hits}

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 🔤 Совпадения по тексту")
        if sub_results.empty:
            st.info("Нет точных совпадений.")
        else:
            st.caption(f"{len(sub_results)} результатов")
            for _, row in sub_results.head(10).iterrows():
                show_org_result(int(row["id"]))
            if len(sub_results) > 10:
                st.caption(f"... и ещё {len(sub_results) - 10}")

    with col_right:
        st.markdown("#### 🤖 Похожие по смыслу (AI)")
        for nid, score in sem_hits:
            pct = f"  <span style='color:#f5a623;font-size:12px'>({score*100:.0f}% схожесть)</span>"
            show_org_result(nid, score_label=f"  — {score*100:.0f}%")

st.markdown("---")

# ── Main view ─────────────────────────────────────────────────────────────────
current_id = st.session_state.current_id

if current_id is None:
    # Home: clickable top-level list
    st.markdown("### Топ-уровневые ведомства")
    top = df[df["depth"] == 1].sort_values("name_ru")
    for _, row in top.iterrows():
        nid = int(row["id"])
        child_count = len(id_to_children.get(nid, []))
        c1, c2, c3 = st.columns([7, 2, 1])
        c1.write(row["name_ru"])
        c2.write(f"{child_count} дочерних")
        if c3.button("→", key=f"home_{nid}"):
            navigate_to(nid)

else:
    sel_name = str(id_to_name.get(current_id, current_id))
    sel_row  = df[df["id"] == current_id]

    # ── Breadcrumb ────────────────────────────────────────────────────────
    ancestors  = get_ancestors(current_id, id_to_parent, id_to_name)
    full_path  = ancestors + [(current_id, sel_name)]

    st.markdown("#### 📍 Путь от корня")
    crumb_cols = st.columns(len(full_path))
    for i, (anc_id, anc_name) in enumerate(full_path):
        if anc_id == current_id:
            crumb_cols[i].markdown(f"**🔴 {shorten(str(anc_name), 22)}**")
        else:
            if crumb_cols[i].button(shorten(str(anc_name), 22), key=f"crumb_{anc_id}_{i}"):
                navigate_to(anc_id)

    st.markdown("---")

    # ── Stats ─────────────────────────────────────────────────────────────
    children = id_to_children.get(current_id, [])
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Прямых детей", len(children))
    mc2.metric("Всего в структуре", f"{len(df[df['path'].str.contains(f'/{current_id}/')])-1:,}")
    if not sel_row.empty:
        mc3.metric("Глубина узла", int(sel_row.iloc[0]["depth"]))
    if current_id in id_to_parent:
        if mc4.button("↑ К родителю"):
            navigate_to(id_to_parent[current_id])

    st.markdown(f"### {sel_name}")

    # ── Graph ─────────────────────────────────────────────────────────────
    st.caption("💡 Нажмите на узел — название скопируется в буфер")
    render_graph(current_id, id_to_name, id_to_parent, id_to_children)

    # ── Direct children table with → buttons ──────────────────────────────
    if children:
        st.markdown("---")
        st.subheader(f"Дочерние организации ({len(children)})")
        direct = sorted(children, key=lambda x: -len(id_to_children.get(x, [])))
        hc = st.columns([1, 7, 2, 1])
        hc[0].markdown("**ID**")
        hc[1].markdown("**Название**")
        hc[2].markdown("**Дочерних**")
        hc[3].markdown("**Открыть**")
        for cid in direct:
            rc = st.columns([1, 7, 2, 1])
            rc[0].write(cid)
            rc[1].write(str(id_to_name.get(cid) or cid))
            rc[2].write(len(id_to_children.get(cid, [])))
            if rc[3].button("→", key=f"ch_{cid}"):
                navigate_to(cid)
    else:
        st.info("Эта организация не имеет дочерних структур.")
