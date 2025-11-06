import itertools
import io
import json
import zipfile
from pathlib import Path
from typing import Optional, Dict, Tuple, Set, List

import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

# Optional for interactive network
try:
    from pyvis.network import Network
    from streamlit.components.v1 import html as st_html
    HAVE_PYVIS = True
except Exception:
    HAVE_PYVIS = False

# Try Louvain; fall back to Greedy Modularity if not present
try:
    from networkx.algorithms.community import louvain_communities as _louvain
    HAVE_LOUVAIN = True
except Exception:
    from networkx.algorithms.community import greedy_modularity_communities as _greedy_mod
    HAVE_LOUVAIN = False


# -------------------- Presets --------------------
def load_sample_workload(name: str) -> pd.DataFrame:
    if name == "OLTP (point lookups)":
        return pd.DataFrame({
            "query_id": ["Q1","Q2","Q3","Q4","Q5","Q6"],
            "tables": ["Customer","Product","Region","Time","Customer","Product"],
            "frequency": [300, 280, 150, 160, 320, 260]
        })
    if name == "OLAP (joins)":
        return pd.DataFrame({
            "query_id": ["Q1","Q2","Q3","Q4","Q5"],
            "tables": [
                "Sales,Customer,Product,Time",
                "Sales,Product,Region",
                "Sales,Customer,Region,Time",
                "Sales,Supplier,Product",
                "Sales,Customer,Product"
            ],
            "frequency": [220, 180, 160, 140, 200]
        })
    # Mixed (default)
    return pd.DataFrame({
        "query_id": ["Q1","Q2","Q3","Q4","Q5","Q6","Q7"],
        "tables": [
            "Sales,Customer",
            "Sales,Product,Region",
            "Customer",
            "Sales,Product,Time",
            "Sales,Supplier,Product",
            "Customer,Region",
            "Sales,Product,Customer",
        ],
        "frequency": [200, 150, 300, 140, 120, 90, 180]
    })


# -------------------- Graph Build --------------------
def build_coaccess_graph(workload_df: pd.DataFrame,
                         table_sizes: Optional[Dict[str, int]] = None) -> nx.Graph:
    if table_sizes is None:
        table_sizes = {}

    G = nx.Graph()
    table_set: Set[str] = set()
    for row in workload_df.itertuples(index=False):
        tabs = [t.strip() for t in str(row.tables).split(",") if t.strip()]
        table_set.update(tabs)
    for t in table_set:
        G.add_node(t, size=int(table_sizes.get(t, 1)))

    for row in workload_df.itertuples(index=False):
        tabs = [t.strip() for t in str(row.tables).split(",") if t.strip()]
        freq = int(row.frequency)
        if len(tabs) >= 2:
            for a, b in itertools.combinations(sorted(set(tabs)), 2):
                if G.has_edge(a, b):
                    G[a][b]["weight"] += freq
                else:
                    G.add_edge(a, b, weight=freq)

    if G.number_of_edges() > 0:
        max_w = max(w for *_, w in G.edges.data("weight"))
        for _, _, d in G.edges(data=True):
            d["norm_weight"] = (d["weight"] / max_w) if max_w > 0 else 0.0
    return G


# -------------------- α Reweighting --------------------
def apply_alpha_weights(G: nx.Graph, alpha: float,
                        in_key: str = "weight", out_key: str = "alpha_weight"):
    if G.number_of_edges() == 0:
        return
    all_weights = [float(d.get(in_key, 0.0)) for _, _, d in G.edges(data=True)]
    max_w = max(all_weights) if all_weights else 0.0
    if max_w <= 0:
        for _, _, d in G.edges(data=True):
            d[out_key] = float(d.get(in_key, 0.0))
        return
    for _, _, d in G.edges(data=True):
        base = float(d.get(in_key, 0.0))
        norm = base / max_w
        d[out_key] = (norm ** alpha) * max_w


# -------------------- Partitioning (base splits) --------------------
def split_kl(H: nx.Graph, weight_key="alpha_weight") -> Tuple[Set[str], Set[str]]:
    a, b = nx.algorithms.community.kernighan_lin_bisection(H, weight=weight_key)
    return set(a), set(b)

def split_spectral(H: nx.Graph, weight_key="alpha_weight") -> Tuple[Set[str], Set[str]]:
    """Fiedler vector split: nodes with positive vs negative entries."""
    if H.number_of_nodes() < 2 or H.number_of_edges() == 0:
        nodes = list(H.nodes())
        half = len(nodes)//2
        return set(nodes[:half]), set(nodes[half:])
    # Build weighted Laplacian (dense; fine for our small graphs)
    nodes = list(H.nodes())
    idx = {n:i for i,n in enumerate(nodes)}
    n = len(nodes)
    W = np.zeros((n, n), dtype=float)
    for u, v, d in H.edges(data=True):
        w = float(d.get(weight_key, d.get("weight", 1.0)))
        i, j = idx[u], idx[v]
        W[i, j] = W[j, i] = w
    D = np.diag(W.sum(axis=1))
    L = D - W
    # Smallest eigenvalue ~0 (connected component); take second smallest eigenvector
    vals, vecs = np.linalg.eigh(L)
    if len(vals) < 2:
        half = n//2
        return set(nodes[:half]), set(nodes[half:])
    fied = vecs[:, 1]
    # If all equal (degenerate), fall back to even split
    if np.allclose(fied, fied[0]):
        half = n//2
        return set(nodes[:half]), set(nodes[half:])
    # Split by median (robust to sign flips)
    thr = np.median(fied)
    A = {nodes[i] for i in range(n) if fied[i] >= thr}
    B = set(nodes) - A
    if len(A) == 0 or len(B) == 0:
        # fallback to even split
        half = n//2
        return set(nodes[:half]), set(nodes[half:])
    return A, B

def split_louvain_or_greedy(H: nx.Graph, weight_key="alpha_weight") -> List[Set[str]]:
    """Return a list of communities; weight key is used if available."""
    if HAVE_LOUVAIN:
        try:
            comms = _louvain(H, weight=weight_key, seed=42)
            return [set(c) for c in comms]
        except Exception:
            pass
    # Fallback: Greedy modularity
    comms = _greedy_mod(H, weight=weight_key)
    return [set(c) for c in comms]


# -------------------- k-way strategies --------------------
def kl_bisection(G: nx.Graph, weight_key: str = "alpha_weight") -> Tuple[Set[str], Set[str]]:
    nodes = list(G.nodes(data=True))
    if len(nodes) < 2:
        return (set(G.nodes()), set())
    if G.number_of_edges() == 0:
        sorted_nodes = sorted(nodes, key=lambda x: x[1].get('size', 1), reverse=True)
        A, B = set(), set()
        size_A = size_B = 0
        for node, data in sorted_nodes:
            if size_A <= size_B:
                A.add(node); size_A += data.get('size', 1)
            else:
                B.add(node); size_B += data.get('size', 1)
        return A, B

    A, B = set(), set()
    size_A = size_B = 0
    for comp in sorted(nx.connected_components(G), key=len, reverse=True):
        H = G.subgraph(comp).copy()
        comp_nodes = list(H.nodes(data=True))
        if len(comp_nodes) < 2 or H.number_of_edges() == 0:
            for u, data in comp_nodes:
                if size_A <= size_B:
                    A.add(u); size_A += data.get('size', 1)
                else:
                    B.add(u); size_B += data.get('size', 1)
            continue
        a, b = split_kl(H, weight_key=weight_key)
        sa = sum(G.nodes[n].get('size',1) for n in a)
        sb = sum(G.nodes[n].get('size',1) for n in b)
        if size_A <= size_B:
            A.update(a); size_A += sa
            B.update(b); size_B += sb
        else:
            A.update(b); size_A += sb
            B.update(a); size_B += sa
    return A, B

def recursive_kway_bisect(G: nx.Graph, k: int, base_split, weight_key="alpha_weight") -> List[Set[str]]:
    """Recursively split largest cluster by base_split until k clusters."""
    clusters = [set(G.nodes())]
    while len(clusters) < k:
        idx = max(range(len(clusters)), key=lambda i: len(clusters[i]))
        nodes = clusters.pop(idx)
        if len(nodes) < 2:
            clusters.append(nodes); break
        H = G.subgraph(nodes).copy()
        if H.number_of_edges() == 0:
            lst = list(nodes)
            half = len(lst)//2
            clusters.extend([set(lst[:half]), set(lst[half:])])
        else:
            a, b = base_split(H, weight_key=weight_key)
            clusters.extend([set(a), set(b)])
    return clusters

def kway_from_communities(G: nx.Graph, communities: List[Set[str]], k: int) -> List[Set[str]]:
    """Merge smallest communities until exactly k groups."""
    comms = [set(c) for c in communities if len(c) > 0]
    if len(comms) == 0:
        return [set(G.nodes())]
    while len(comms) > k:
        # merge two smallest
        comms = sorted(comms, key=len)
        merged = comms[0] | comms[1]
        comms = [merged] + comms[2:]
    while len(comms) < k:
        # split largest evenly (fallback)
        comms = sorted(comms, key=len, reverse=True)
        big = list(comms[0])
        half = len(big)//2
        comms = [set(big[:half]), set(big[half:])] + comms[1:]
    return comms


# -------------------- Metrics --------------------
def edge_cut_fraction_2way(G: nx.Graph, A: Set[str], B: Set[str], weight_key: str = "alpha_weight") -> float:
    total_w = cut_w = 0.0
    for u, v, d in G.edges(data=True):
        w = float(d.get(weight_key, 1.0))
        total_w += w
        if (u in A and v in B) or (u in B and v in A):
            cut_w += w
    return (cut_w / total_w) if total_w > 0 else 0.0

def edge_cut_fraction_kway(G: nx.Graph, clusters: List[Set[str]], weight_key="alpha_weight") -> float:
    label = {}
    for i, c in enumerate(clusters):
        for n in c:
            label[n] = i
    total_w = cut_w = 0.0
    for u, v, d in G.edges(data=True):
        w = float(d.get(weight_key, 1.0))
        total_w += w
        if label.get(u) != label.get(v):
            cut_w += w
    return (cut_w / total_w) if total_w > 0 else 0.0

def modularity_value(G: nx.Graph, communities: List[Set[str]], weight_key: str = "alpha_weight") -> float:
    try:
        from networkx.algorithms.community.quality import modularity
        return modularity(G, communities, weight=weight_key)
    except Exception:
        return float("nan")

def balance_ratio_count_kway(clusters: List[Set[str]]) -> float:
    sizes = [len(c) for c in clusters if len(c) > 0]
    if not sizes: return 1.0
    return max(sizes) / max(min(sizes), 1)

def balance_ratio_storage_kway(G: nx.Graph, clusters: List[Set[str]]) -> float:
    stor = [sum(G.nodes[n].get('size', 1) for n in c) for c in clusters if len(c) > 0]
    if not stor: return 1.0
    return max(stor) / max(min(stor), 1)


# -------------------- Visualization --------------------
def draw_graph_matplotlib(G: nx.Graph, pos: dict, communities=None,
                          title: str = "", highlight_cut=False):
    fig = plt.figure(figsize=(7.2, 5.2))
    if communities is None:
        node_colors = ["#4c78a8"] * G.number_of_nodes()
        cut_edges = set()
        label = {}
    else:
        palette = ["#4c78a8","#f58518","#54a24b","#b279a2","#ff9da6","#9d755d","#bab0ac","#e45756"]
        label = {}
        for i, c in enumerate(communities):
            for n in c:
                label[n] = i
        node_colors = [palette[label.get(n,0) % len(palette)] for n in G.nodes()]
        cut_edges = {(u, v) for u, v in G.edges() if label.get(u) != label.get(v)}

    widths = [1.0 + 4.0 * float(d.get("norm_weight", 0.0)) for _, _, d in G.edges(data=True)]
    nx.draw_networkx_nodes(G, pos, node_size=820, node_color=node_colors, linewidths=0.3, edgecolors="#222")
    if highlight_cut and communities is not None:
        intra_edges = [(u, v) for u, v in G.edges() if (u, v) not in cut_edges and (v, u) not in cut_edges]
        nx.draw_networkx_edges(G, pos, edgelist=intra_edges, width=1.0, alpha=0.7)
        nx.draw_networkx_edges(G, pos, edgelist=list(cut_edges), width=2.8, alpha=0.95, edge_color="#e45756")
    else:
        nx.draw_networkx_edges(G, pos, width=widths, alpha=0.85)
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight="bold")
    plt.title(title)
    plt.axis("off")
    st.pyplot(fig, use_container_width=True)

def render_pyvis(G: nx.Graph, clusters: List[Set[str]]) -> str:
    if not HAVE_PYVIS:
        st.info("Install 'pyvis' to view the interactive network:  pip install pyvis")
        return ""
    label = {}
    for i, c in enumerate(clusters):
        for n in c:
            label[n] = i

    net = Network(height="650px", width="100%", bgcolor="#ffffff",
                  font_color="#000000", notebook=False, cdn_resources="remote")
    net.set_options("""
    {
      "physics": {"stabilization": true,
        "barnesHut": {"gravitationalConstant": -18000, "springLength": 150}},
      "interaction": {"hover": true}
    }
    """)

    for n, data in G.nodes(data=True):
        group = label.get(n, 0)
        size = data.get('size', 1)
        title = f"Table: {n}<br>Size: {size}"
        net.add_node(n, label=n, title=title, group=group, value=size)

    max_alpha_w = 0.0
    for _, _, d in G.edges(data=True):
        max_alpha_w = max(max_alpha_w, float(d.get("alpha_weight", d.get("weight", 1.0))))
    max_alpha_w = max(max_alpha_w, 1.0)

    for u, v, d in G.edges(data=True):
        w_alpha = float(d.get("alpha_weight", d.get("weight", 1.0)))
        edge_width = 1 + 5 * (w_alpha / max_alpha_w)  # ~1..6
        net.add_edge(u, v, value=edge_width, title=f"α-weight: {w_alpha:.2f}")

    html_string = net.generate_html(notebook=False)
    st_html(html_string, height=680)
    return html_string


# -------------------- UI --------------------
st.set_page_config(page_title="VizFrag — Workload-Aware Fragmentation Visualizer", layout="wide")

# Light CSS polish
st.markdown("""
<style>
/* tighter top padding, subtle cards */
.block-container { padding-top: 1rem; }
div[data-testid="stMetricValue"] { font-weight: 700; }
div[data-testid="stMetricDelta"] { font-weight: 600; }
hr { margin: 0.5rem 0 1rem 0; }
.badge { display:inline-block; padding:3px 8px; border-radius:999px; background:#eef2ff; color:#3730a3; font-size:12px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

st.title("VizFrag — Workload-Aware Fragmentation Visualizer")
st.caption("Workload → Co-access graph → α-weighted partitioning → Metrics & Visuals")

with st.sidebar:
    st.header("Dataset")
    preset = st.selectbox("Preset", ["Mixed (default)", "OLTP (point lookups)", "OLAP (joins)"], index=0)
    uploaded = st.file_uploader("Upload workload CSV", type=["csv"])

    st.header("Model")
    algo = st.selectbox("Partitioning Algorithm",
                        ["K–L (Kernighan–Lin)", "Spectral (Fiedler)", "Louvain / Greedy"])
    alpha = st.slider("Network penalty α (non-linear contrast)", 0.1, 3.0, 1.0, 0.1)
    k = st.slider("Fragments (k-way)", 2, 8, 2, 1)
    seed = st.slider("Layout seed", 0, 999, 42, 1)
    highlight_cut = st.checkbox("Highlight cut edges (static)", value=True)
    show_alpha_sweep = st.checkbox("Show α sensitivity (k=2 only)", value=False)

    st.header("Table Sizes (JSON)")
    default_sizes_str = """{
  "Sales": 1000,
  "Customer": 300,
  "Product": 500,
  "Region": 100,
  "Time": 100,
  "Supplier": 200
}"""
    table_sizes_json = st.text_area("Sizes JSON", value=default_sizes_str, height=180)

    run_btn = st.button("Build & Partition", type="primary")

# Data load
if uploaded is not None:
    try:
        workload = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.stop()
    required = {"query_id", "tables", "frequency"}
    if not required.issubset(workload.columns):
        st.error(f"CSV must have columns: {required}")
        st.stop()
else:
    workload = load_sample_workload("Mixed" if preset == "Mixed (default)" else preset)

# Parse sizes JSON
try:
    user_table_sizes = json.loads(table_sizes_json or "{}")
except json.JSONDecodeError:
    st.error("Invalid JSON in Table Sizes."); st.stop()

all_tables = set()
for tables_str in workload['tables']:
    all_tables.update([t.strip() for t in str(tables_str).split(",") if t.strip()])
final_sizes = {t: int(user_table_sizes.get(t, 1)) for t in all_tables}
if len(final_sizes) != len(user_table_sizes):
    st.info("Some tables were not in your JSON and defaulted to size=1.")

# Build graph
G = build_coaccess_graph(workload, table_sizes=final_sizes)
if G.number_of_edges() == 0:
    st.warning("No co-access edges (likely OLTP). Using size-aware fallback; edge-cut/modularity aren’t informative.")

# Tabs layout
tab_overview, tab_graphs, tab_analysis, tab_export = st.tabs(["Overview", "Graphs", "Analysis", "Export"])

with tab_overview:
    st.markdown(f'<span class="badge">Algorithm</span> {algo} &nbsp; &nbsp; '
                f'<span class="badge">k</span> {k} &nbsp; &nbsp; '
                f'<span class="badge">α</span> {alpha:.2f}', unsafe_allow_html=True)
    st.write("— Upload a workload or pick a preset. Tune **α** to change weight contrast, choose an algorithm, pick **k**, then run.")
    with st.expander("Workload preview"):
        st.dataframe(workload, use_container_width=True)

with tab_graphs:
    if run_btn:
        pos = nx.spring_layout(G, seed=seed)
        apply_alpha_weights(G, alpha, in_key="weight", out_key="alpha_weight")

        # Choose base split function for recursive k-way
        if algo.startswith("K–L"):
            base = lambda H, weight_key="alpha_weight": split_kl(H, weight_key)
            clusters = recursive_kway_bisect(G, k, base_split=base, weight_key="alpha_weight")
        elif algo.startswith("Spectral"):
            base = lambda H, weight_key="alpha_weight": split_spectral(H, weight_key)
            clusters = recursive_kway_bisect(G, k, base_split=base, weight_key="alpha_weight")
        else:
            # Community method: get communities then merge/trim to k
            comms = split_louvain_or_greedy(G, weight_key="alpha_weight")
            clusters = kway_from_communities(G, comms, k)

        colA, colB = st.columns(2)
        with colA:
            st.subheader("Before (unfragmented)")
            draw_graph_matplotlib(G, pos, communities=None, title="Before", highlight_cut=False)
        with colB:
            st.subheader("After (partitioned)")
            draw_graph_matplotlib(G, pos, communities=clusters, title=f"After — {algo}", highlight_cut=highlight_cut)

        st.subheader("Interactive Graph")
        html_string = render_pyvis(G, clusters)
        st.caption("Node size ≈ table size. Edge width ≈ α-weighted co-access.")

    else:
        st.info("Click **Build & Partition** to render the graphs.")

with tab_analysis:
    if run_btn:
        # Metrics
        if k == 2:
            ec = edge_cut_fraction_2way(G, clusters[0], clusters[1], weight_key="alpha_weight")
        else:
            ec = edge_cut_fraction_kway(G, clusters, weight_key="alpha_weight")
        mod = modularity_value(G, clusters, weight_key="alpha_weight")
        bal_c = balance_ratio_count_kway(clusters)
        bal_s = balance_ratio_storage_kway(G, clusters)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Edge-cut (α-weighted)", f"{ec*100:.2f}%")
        m2.metric("Modularity (α-weighted)", "n/a" if pd.isna(mod) else f"{mod:.4f}")
        m3.metric("Balance (count max/min)", f"{bal_c:.2f}")
        m4.metric("Balance (storage max/min)", f"{bal_s:.2f}")
        st.divider()

        # Fragment table
        rows = []
        for i, c in enumerate(clusters, start=1):
            rows.append({
                "Fragment": i,
                "Tables": len(c),
                "Storage Size": sum(G.nodes[n].get('size', 1) for n in c),
                "Members": ", ".join(sorted(c))
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # Alpha sweep for k=2
        if show_alpha_sweep and k == 2 and G.number_of_edges() > 0:
            st.subheader("α Sensitivity (k=2)")
            sweep = [0.5, 1.0, 1.5, 2.0, 2.5]
            rows = []
            for a in sweep:
                apply_alpha_weights(G, a, in_key="weight", out_key="alpha_weight")
                if algo.startswith("K–L"):
                    A, B = kl_bisection(G, weight_key="alpha_weight")
                elif algo.startswith("Spectral"):
                    A, B = recursive_kway_bisect(G, 2, base_split=lambda H,weight_key="alpha_weight": split_spectral(H, weight_key),
                                                 weight_key="alpha_weight")
                else:
                    comms = split_louvain_or_greedy(G, weight_key="alpha_weight")
                    A, B = kway_from_communities(G, comms, 2)
                    A, B = A[0], A[1] if isinstance(B, list) else B
                a_ec = edge_cut_fraction_2way(G, A, B, weight_key="alpha_weight")
                a_mod = modularity_value(G, [A, B], weight_key="alpha_weight")
                rows.append({"alpha": a, "edge_cut_%": round(a_ec*100, 2),
                             "modularity": None if pd.isna(a_mod) else round(a_mod, 4)})
            df = pd.DataFrame(rows).set_index("alpha")
            st.line_chart(df[["edge_cut_%"]])
            st.dataframe(df, use_container_width=True)

    else:
        st.info("Run a partition to see metrics and sensitivity.")

with tab_export:
    if run_btn:
        # Recompute metrics (cheap) for export payload
        if k == 2:
            ec = edge_cut_fraction_2way(G, clusters[0], clusters[1], weight_key="alpha_weight")
        else:
            ec = edge_cut_fraction_kway(G, clusters, weight_key="alpha_weight")
        mod = modularity_value(G, clusters, weight_key="alpha_weight")
        bal_c = balance_ratio_count_kway(clusters)
        bal_s = balance_ratio_storage_kway(G, clusters)

        metrics_payload = {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "alpha": alpha, "k": k, "algorithm": algo,
            "edge_cut_pct": round(ec*100,2),
            "modularity": None if pd.isna(mod) else round(mod, 4),
            "balance_count": round(bal_c, 2),
            "balance_size": round(bal_s, 2),
            "fragments": [
                {"id": i+1, "tables": sorted(list(c)),
                 "storage_size": sum(G.nodes[n].get('size',1) for n in c)}
                for i, c in enumerate(clusters)
            ]
        }
        st.download_button("Download metrics.json",
                           data=json.dumps(metrics_payload, indent=2),
                           file_name="metrics.json", mime="application/json")

        # Partitions CSV
        part_rows = []
        for i, c in enumerate(clusters, start=1):
            for n in sorted(c):
                part_rows.append({"fragment": i, "table": n, "size": G.nodes[n].get('size',1)})
        part_csv = pd.DataFrame(part_rows).to_csv(index=False).encode("utf-8")
        st.download_button("Download partitions.csv", data=part_csv,
                           file_name="partitions.csv", mime="text/csv")

        # Interactive HTML
        # Recreate α weights (in case user navigated tabs)
        apply_alpha_weights(G, alpha, in_key="weight", out_key="alpha_weight")
        html_string = render_pyvis(G, clusters)
        if html_string:
            st.download_button("Download interactive_graph.html",
                               data=html_string,
                               file_name="interactive_graph.html",
                               mime="text/html")

        # One-click ZIP
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("metrics.json", json.dumps(metrics_payload, indent=2))
            z.writestr("partitions.csv", part_csv)
            if html_string:
                z.writestr("interactive_graph.html", html_string)
        st.download_button("Download results.zip", data=zip_buf.getvalue(),
                           file_name="vizfrag_results.zip", mime="application/zip")
    else:
        st.info("Run once, then export your results.")