import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
import tempfile, os
from io import StringIO

st.set_page_config(page_title="Граф государственных органов", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_excel("all orgs.xlsx")
    # Keep only active orgs in the main tree
    df = df[~df["deleted"]].copy()
    df = df[df["path"].str.startswith("77/") | (df["id"] == 77)].copy()
    df["depth"] = df["path"].str.count("/") - 1
    df["name_ru"] = df["name_ru"].fillna("").str.strip()
    # Filter obvious test/junk entries
    junk = {"Удалить", "Удалить1", "удалить", "Тест", "test", "test 0404", "тест 0404", "54", "62"}
    df = df[~df["name_ru"].isin(junk)].copy()
    return df.reset_index(drop=True)

@st.cache_data
def build_lookups(df_json):
    df = pd.read_json(StringIO(df_json), orient="records")
    id_to_name = dict(zip(df["id"], df["name_ru"]))
    id_to_parent = {}
    for _, row in df.iterrows():
        if pd.notna(row["parent_id"]):
            id_to_parent[int(row["id"])] = int(row["parent_id"])
    id_to_children = {}
    for child_id, parent_id in id_to_parent.items():
        id_to_children.setdefault(parent_id, []).append(child_id)
    return id_to_name, id_to_parent, id_to_children

def get_ancestors(node_id, id_to_parent, id_to_name):
    path = []
    current = node_id
    visited = set()
    while current in id_to_parent and current not in visited:
        visited.add(current)
        parent = id_to_parent[current]
        path.append((parent, id_to_name.get(parent, str(parent))))
        current = parent
    return list(reversed(path))

def get_subtree(node_id, id_to_children, max_depth):
    result = []
    queue = [(node_id, 0)]
    while queue:
        curr, depth = queue.pop(0)
        result.append((curr, depth))
        if depth < max_depth:
            for child in id_to_children.get(curr, []):
                queue.append((child, depth + 1))
    return result

def shorten(name, n=60):
    name = str(name) if not isinstance(name, str) else name
    return name[:n] + "..." if len(name) > n else name

def build_pyvis(center_id, id_to_name, id_to_parent, id_to_children, max_depth, show_ancestors):
    net = Network(height="620px", width="100%", directed=True, bgcolor="#1a1a2e", font_color="white")
    net.barnes_hut(spring_length=200, spring_strength=0.05, damping=0.09)

    added_nodes = set()
    edges = []

    # Subtree nodes
    subtree = get_subtree(center_id, id_to_children, max_depth)
    depth_map = {nid: d for nid, d in subtree}

    depth_colors = {
        0: "#e94560",   # center — red
        1: "#f5a623",   # children — orange
        2: "#7ed6df",   # grandchildren — teal
        3: "#badc58",   # level 3 — green
    }

    for nid, depth in subtree:
        color = depth_colors.get(depth, "#a29bfe")
        size = max(15, 35 - depth * 7)
        raw_name = id_to_name.get(nid) or str(nid)
        title = str(raw_name)
        label = shorten(title)
        net.add_node(nid, label=label, title=title, color=color, size=size,
                     font={"size": 12 if depth > 0 else 14})
        added_nodes.add(nid)
        if nid in id_to_parent and id_to_parent[nid] in added_nodes:
            edges.append((id_to_parent[nid], nid))

    # Ancestor chain
    if show_ancestors:
        ancestors = get_ancestors(center_id, id_to_parent, id_to_name)
        prev = None
        for anc_id, anc_name in ancestors:
            if anc_id not in added_nodes:
                anc_name_str = str(anc_name) if anc_name else str(anc_id)
                net.add_node(anc_id, label=shorten(anc_name_str), title=anc_name_str,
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

    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "barnesHut": { "springLength": 200, "damping": 0.15 }
      },
      "interaction": { "hover": true, "tooltipDelay": 100 },
      "edges": { "smooth": { "type": "curvedCW", "roundness": 0.2 } }
    }
    """)
    return net

# ── UI ──────────────────────────────────────────────────────────────────────
st.title("Граф государственных органов Казахстана")

df = load_data()
id_to_name, id_to_parent, id_to_children = build_lookups(df.to_json(orient="records"))

# Sidebar controls
with st.sidebar:
    st.header("Настройки")
    show_deleted = False  # already filtered

    max_depth = st.slider("Глубина дерева", min_value=1, max_value=5, value=2,
                          help="Сколько уровней потомков показывать")
    show_ancestors = st.checkbox("Показывать предков", value=True)

    st.markdown("---")
    st.subheader("Статистика")
    st.metric("Всего организаций", f"{len(df):,}")
    st.metric("Макс. глубина", int(df["depth"].max()))

# Search
st.subheader("Поиск организации")
col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_input("Введите название (на русском):", placeholder="Министерство финансов...")
with col2:
    depth_filter = st.selectbox("Уровень (фильтр поиска)", ["Все"] + [str(i) for i in range(0, 8)])

results = pd.DataFrame()
if query.strip():
    mask = df["name_ru"].str.contains(query.strip(), case=False, na=False, regex=False)
    if depth_filter != "Все":
        mask &= df["depth"] == int(depth_filter)
    results = df[mask].sort_values("depth")

if not results.empty:
    st.caption(f"Найдено: {len(results)} организаций")
    display_names = results["name_ru"].tolist()
    selected_name = st.selectbox("Выберите организацию:", display_names, key="org_select")
    selected_row = results[results["name_ru"] == selected_name].iloc[0]
    selected_id = int(selected_row["id"])

    # Breadcrumb
    ancestors = get_ancestors(selected_id, id_to_parent, id_to_name)
    if ancestors:
        crumbs = " › ".join([shorten(n, 40) for _, n in ancestors] + [shorten(selected_name, 40)])
        st.caption(f"Путь: {crumbs}")

    # Stats for selected node
    children = id_to_children.get(selected_id, [])
    subtree_all = get_subtree(selected_id, id_to_children, max_depth=99)
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Прямых потомков", len(children))
    col_b.metric("Всего в поддереве", len(subtree_all) - 1)
    col_c.metric("Глубина узла", int(selected_row["depth"]))

    st.markdown("---")
    st.subheader("Граф")

    net = build_pyvis(selected_id, id_to_name, id_to_parent, id_to_children,
                      max_depth, show_ancestors)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
        net.save_graph(f.name)
        html_content = open(f.name, "r", encoding="utf-8").read()
    os.unlink(f.name)

    click_js = """
    network.on("click", function(params) {
        if (params.nodes.length > 0) {
            var nodeId = params.nodes[0];
            var nodeData = nodes.get(nodeId);
            var fullName = nodeData.title || nodeData.label || String(nodeId);
            var ta = document.createElement("textarea");
            ta.value = fullName;
            ta.style.cssText = "position:fixed;top:0;left:0;opacity:0;";
            document.body.appendChild(ta);
            ta.focus(); ta.select();
            try { document.execCommand('copy'); } catch(e) {}
            document.body.removeChild(ta);
            var t = document.createElement('div');
            t.innerText = '✓ Скопировано: ' + fullName.substring(0, 60) + (fullName.length > 60 ? '...' : '');
            t.style.cssText = 'position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:#27ae60;color:#fff;padding:10px 20px;border-radius:8px;z-index:9999;font-size:13px;max-width:85%;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,0.4);';
            document.body.appendChild(t);
            setTimeout(function(){ t.remove(); }, 2500);
        }
    });
    """
    insert_at = html_content.rfind("</script>")
    html_content = html_content[:insert_at] + click_js + html_content[insert_at:]

    components.html(html_content, height=650, scrolling=False)

    # Subtree table up to max_depth
    subtree_nodes = get_subtree(selected_id, id_to_children, max_depth)[1:]  # skip root itself
    if subtree_nodes:
        st.markdown("---")
        st.subheader(f"Все дочерние организации (глубина до {max_depth})")
        table_data = []
        for nid, rel_depth in subtree_nodes:
            table_data.append({
                "ID": nid,
                "Глубина": rel_depth,
                "Название": id_to_name.get(nid, str(nid)),
                "Дочерних": len(id_to_children.get(nid, [])),
            })
        tdf = pd.DataFrame(table_data).sort_values(["Глубина", "Дочерних"],
                                                    ascending=[True, False])
        st.dataframe(tdf, use_container_width=True, hide_index=True)

else:
    if query.strip():
        st.info("Ничего не найдено. Попробуйте другой запрос.")
    else:
        st.markdown("### Топ-уровневые ведомства")
        top = df[df["depth"] == 1].sort_values("name_ru")
        top_data = []
        for _, row in top.iterrows():
            nid = int(row["id"])
            sub = get_subtree(nid, id_to_children, max_depth=99)
            top_data.append({
                "ID": nid,
                "Организация": row["name_ru"],
                "Всего в структуре": len(sub) - 1,
            })
        st.dataframe(
            pd.DataFrame(top_data).sort_values("Всего в структуре", ascending=False),
            use_container_width=True, hide_index=True
        )
