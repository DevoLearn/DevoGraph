import networkx as nx
import pandas as pd


def build_weighted_digraph(edges: pd.DataFrame) -> nx.DiGraph:
    """
    Build a directed graph from the edges of one timepoint.

    Two neurons can have a chemical and an electrical connection in the same
    direction. A DiGraph holds one edge per direction, so their weights are added.
    """
    total = edges.groupby(['source_name', 'target_name'], sort=False, as_index=False)['weight'].sum()
    return nx.from_pandas_edgelist(
        total,
        source='source_name',
        target='target_name',
        edge_attr='weight',
        create_using=nx.DiGraph()
    )
