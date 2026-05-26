import streamlit as st
import pandas as pd
from pyvis.network import Network
import streamlit.components.v1 as components
import tempfile, os
from io import StringIO

st.set_page_config(page_title="Граф государственных органов", layout="wide")

# ── Data loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_excel("all orgs.xlsx")
    df = df[~df["deleted"]].copy()
    df = df[df["path"].str.startswith("77/") | (df["id"] == 77)].copy()
    df["depth"] = df["path"].str.count("/") - 1
    df["name_ru"] = df["name_ru"].fillna("").str.strip()
    junk = {"Удалить", "Удалить1", "удалить", "Тест", "test", "test 0404", "тест 0404", "54", "62"}
    df = df[~df["name_ru"].isin(junk)].copy()
    return df.reset_index(drop=True)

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

# ── Helpers ──────────────────────────────────────────────────────────────────
def shorten(name, n=55):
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

def get_subtree(node_id, id_to_children, max_depth):
    result, queue = [], [(node_id, 0)]
    while queue:
        curr, depth = queue.pop(0)
        result.append((curr, depth))
        if depth < max_depth:
            for child in id_to_children.get(curr, []):
                queue.append((child, depth + 1))
    return result

def navigate_to(nid):
    st.session_state.current_id = nid
    st.rerun()

# ── Graph builder ─────────────────────────────────────────────────────────────
def build_pyvis(center_id, id_to_name, id_to_parent, id_to_children, max_depth, show_ancestors):
    net = Network(height="600px", width="100%", directed=True, bgcolor="#1a1a2e", font_color="white")
    net.barnes_hut(spring_length=200, spring_strength=0.05, damping=0.09)

    added_nodes, edges = set(), []
    depth_colors = {0: "#e94560", 1: "#f5a623", 2: "#7ed6df", 3: "#badc58"}

    for nid, depth in get_subtree(center_id, id_to_children, max_depth):
        title = str(id_to_name.get(nid) or nid)
        net.add_node(nid, label=shorten(title), title=title,
                     color=depth_colors.get(depth, "#a29bfe"),
                     size=max(15, 35 - depth * 7),
                     font={"size": 13 if depth == 0 else 11})
        added_nodes.add(nid)
        if nid in id_to_parent and id_to_parent[nid] in added_nodes:
            edges.append((id_to_parent[nid], nid))

    if show_ancestors:
        ancestors = get_ancestors(center_id, id_to_parent, id_to_name)
        prev = None
        for anc_id, anc_name in ancestors:
            if anc_id not in added_nodes:
                net.add_node(anc_id, label=shorten(str(anc_name)), title=str(anc_name),
                             color="#636e72", size=14, font={"size": 11})
                added_nodes.add(anc_id)
            if prev is not None:
                edges.append((prev, anc_id))
            prev = anc_id
        if ancestors:
            edges.append((ancestors[-1][0], center_id))

    for src, dst in edges:
        if src in added_nodes and dst in added_nodes:
            net.add_edge(src, dst, color="#636e72", arrows="to")

    net.set_options("""{
      "physics": {"enabled": true, "barnesHut": {"springLength": 200, "damping": 0.15}},
      "interaction": {"hover": true, "tooltipDelay": 100},
      "edges": {"smooth": {"type": "curvedCW", "roundness": 0.2}}
    }""")
    return net

def render_graph(center_id, id_to_name, id_to_parent, id_to_children, max_depth, show_ancestors):
    net = build_pyvis(center_id, id_to_name, id_to_parent, id_to_children, max_depth, show_ancestors)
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
    components.html(html, height=620, scrolling=False)

# ── Session state ─────────────────────────────────────────────────────────────
if "current_id" not in st.session_state:
    st.session_state.current_id = None

# ── Load data ─────────────────────────────────────────────────────────────────
df = load_data()
id_to_name, id_to_parent, id_to_children = build_lookups(df.to_json(orient="records"))

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Настройки")
    max_depth = st.slider("Глубина дерева", 1, 5, 2)
    show_ancestors = st.checkbox("Показывать предков", value=True)
    st.markdown("---")
    st.subheader("Статистика")
    st.metric("Всего организаций", f"{len(df):,}")
    st.metric("Макс. глубина", int(df["depth"].max()))
    if st.session_state.current_id and st.button("🏠 На главную"):
        st.session_state.current_id = None
        st.rerun()

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("Граф государственных органов Казахстана")

# ── Search ────────────────────────────────────────────────────────────────────
with st.expander("🔍 Поиск организации", expanded=st.session_state.current_id is None):
    sc1, sc2 = st.columns([3, 1])
    with sc1:
        query = st.text_input("Введите название (на русском):", placeholder="Министерство финансов...", label_visibility="collapsed")
    with sc2:
        depth_filter = st.selectbox("Уровень", ["Все"] + [str(i) for i in range(0, 8)], label_visibility="collapsed")

    if query.strip():
        mask = df["name_ru"].str.contains(query.strip(), case=False, na=False, regex=False)
        if depth_filter != "Все":
            mask &= df["depth"] == int(depth_filter)
        results = df[mask].sort_values("depth")

        if results.empty:
            st.info("Ничего не найдено. Попробуйте другой запрос.")
        else:
            st.caption(f"Найдено: {len(results)}")
            sel_name = st.selectbox("Выберите:", results["name_ru"].tolist(), key="org_select")
            sel_row = results[results["name_ru"] == sel_name].iloc[0]
            sel_id = int(sel_row["id"])

            # Show full path from root
            ancestors = get_ancestors(sel_id, id_to_parent, id_to_name)
            if ancestors:
                path_parts = [str(n) for _, n in ancestors] + [sel_name]
                st.markdown("**Путь от корня:**")
                st.markdown(" › ".join([f"`{shorten(p, 40)}`" for p in path_parts]))

            if st.button("Открыть организацию →", type="primary"):
                st.session_state.current_id = sel_id
                st.rerun()

# ── Main view ──────────────────────────────────────────────────────────────────
current_id = st.session_state.current_id

if current_id is None:
    # ── Home: top-level table ──────────────────────────────────────────────
    st.markdown("### Топ-уровневые ведомства")
    top = df[df["depth"] == 1].sort_values("name_ru")
    for _, row in top.iterrows():
        nid = int(row["id"])
        sub_count = len(get_subtree(nid, id_to_children, 99)) - 1
        c1, c2, c3 = st.columns([6, 2, 1])
        c1.write(row["name_ru"])
        c2.write(f"{sub_count:,} орг.")
        if c3.button("→", key=f"home_{nid}"):
            navigate_to(nid)

else:
    # ── Org detail view ────────────────────────────────────────────────────
    sel_name = str(id_to_name.get(current_id, current_id))
    sel_row  = df[df["id"] == current_id]

    # Breadcrumb: full path from root, each node clickable
    ancestors = get_ancestors(current_id, id_to_parent, id_to_name)
    full_path = ancestors + [(current_id, sel_name)]

    st.markdown("#### 📍 Путь от корня")
    crumb_cols = st.columns(len(full_path))
    for i, (anc_id, anc_name) in enumerate(full_path):
        if anc_id == current_id:
            crumb_cols[i].markdown(f"**🔴 {shorten(anc_name, 22)}**")
        else:
            if crumb_cols[i].button(shorten(anc_name, 22), key=f"crumb_{anc_id}_{i}"):
                navigate_to(anc_id)

    st.markdown("---")

    # Stats row
    children = id_to_children.get(current_id, [])
    total_sub = len(get_subtree(current_id, id_to_children, 99)) - 1
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Прямых детей", len(children))
    mc2.metric("Всего в структуре", f"{total_sub:,}")
    if not sel_row.empty:
        mc3.metric("Глубина узла", int(sel_row.iloc[0]["depth"]))
    if current_id in id_to_parent:
        parent_id = id_to_parent[current_id]
        if mc4.button(f"↑ Перейти к родителю"):
            navigate_to(parent_id)

    st.markdown(f"### {sel_name}")

    # Graph
    st.subheader("Граф")
    st.caption("💡 Нажмите на узел в графе — полное название скопируется в буфер обмена")
    render_graph(current_id, id_to_name, id_to_parent, id_to_children, max_depth, show_ancestors)

    # Children table with navigation buttons
    if children:
        st.markdown("---")
        st.subheader("Дочерние организации")

        # Direct children (depth 1) — with navigation buttons
        direct = sorted(children, key=lambda x: -len(id_to_children.get(x, [])))
        st.markdown(f"**Прямые дочерние ({len(direct)})**")
        hc = st.columns([1, 6, 2, 1])
        hc[0].markdown("**ID**"); hc[1].markdown("**Название**")
        hc[2].markdown("**Дочерних**"); hc[3].markdown("**Открыть**")
        for cid in direct:
            rc = st.columns([1, 6, 2, 1])
            rc[0].write(cid)
            rc[1].write(str(id_to_name.get(cid) or cid))
            rc[2].write(len(id_to_children.get(cid, [])))
            if rc[3].button("→", key=f"ch_{cid}"):
                navigate_to(cid)

        # Deeper subtree — collapsible dataframe (no buttons for performance)
        if max_depth > 1:
            subtree_nodes = get_subtree(current_id, id_to_children, max_depth)[1:]
            deeper = [(nid, d) for nid, d in subtree_nodes if d > 1]
            if deeper:
                with st.expander(f"Показать всех потомков до глубины {max_depth} ({len(subtree_nodes)} узлов)"):
                    rows = [{
                        "ID": nid,
                        "Глубина": d,
                        "Название": str(id_to_name.get(nid) or nid),
                        "Дочерних": len(id_to_children.get(nid, [])),
                    } for nid, d in subtree_nodes]
                    tdf = pd.DataFrame(rows).sort_values(["Глубина", "Дочерних"], ascending=[True, False])
                    st.dataframe(tdf, use_container_width=True, hide_index=True)
