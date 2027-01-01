import itertools
from typing import Hashable

from repyability.rbd.rbd_graph import RBDGraph


def min_path_sets(
    rbd_graph: RBDGraph,
    curr_node: Hashable,
    solns: dict[Hashable, list[set]],
) -> list[set[Hashable]]:
    """Returns the minimal path sets for an RBDGraph up until curr_node

    Each node's are worked out once, from those of the nodes before it (a
    memoised approach to the k-out-of-n minimal path-set problem), however
    long the chains between them.

    Parameters
    ----------
    rbd_graph : RBDGraph
        The complete RBDGraph
    curr_node : Hashable
        The node to 'go up to', such as the output_node
    solns : dict[Hashable, list[set]]
        The 'memo table' to prevent solving the same subproblem

    Returns
    -------
    list[set[Hashable]]
        The list of minimal path-sets, empty if no path-sets can be made
        (including consideration of the k-out-of-n behaviour)
    """

    waiting = [curr_node]
    while waiting:
        node = waiting[-1]
        before = list(rbd_graph.predecessors(node))
        unsolved = [n for n in before if n not in solns]
        if node in solns or unsolved:
            # Solved by another way to it, or to solve once those before
            # it are.
            if node in solns:
                waiting.pop()
            else:
                waiting.extend(unsolved)
            continue
        waiting.pop()
        if not before:  # the input_node
            solns[node] = [{node}]
            continue
        # Those of the nodes before it that have any, each set with the node
        # in it: [[subproblem1_sets], [subproblem2_sets], ...]
        subproblems = [
            [s | {node} for s in solns[n]] for n in before if solns[n]
        ]
        # Merge them to satisfy the node's k requirement
        # e.g. k = 1, just add all the sets to the list
        # e.g. k = 2, add all possible pairs across subproblems
        #   i.e. if there's 2 subproblems, each with 2 minimal path-sets
        #        (aa, ab, ba, bb) then merge the sets
        #        (aa+ba, aa+bb, ab+ba, ab+bb)
        # and discard the non-minimal ones.
        solns[node] = merge_and_minimalise_subproblem_solns(
            subproblems, rbd_graph.nodes[node]["k"]
        )
        for n in before:
            if rbd_graph.out_degree(n) == 1:
                del solns[n]  # no other node needs them
    return solns[curr_node]


def get_node_in_combinations(n_in: int, k: int) -> list[tuple[int, ...]]:
    """Returns all the indexed-0 node combinations for a k k-out-of-n node with
    n_in predecessors

    e.g. If the k-out-of-n node has k=2, and has 4 predecessors, this will
    return [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)].
    """
    return list(itertools.combinations(range(n_in), k))


def merge_and_minimalise_subproblem_solns(
    all_subproblem_solns: list[list[set[Hashable]]], curr_node_k: int
) -> list[set[Hashable]]:
    """Returns k-wise path-set combinations for the current node"""
    # First get the node-in combinations
    n_in = len(all_subproblem_solns)
    combs = get_node_in_combinations(n_in, curr_node_k)

    # Then form the path-set combinations (or set-additions rather)

    merged_and_minimal_soln: list[set] = []
    for comb in combs:
        # product_candidates are all the subproblem solns we're considering for
        # this combination
        product_candidates: list[list[set]] = [
            all_subproblem_solns[i] for i in comb
        ]

        # itertools.product() performs all the magic for us, basically
        # getting us the '(aa, ab, ba, bb)' we need
        for product_tup in itertools.product(*product_candidates):
            # Now merge the sets, i.e. ({1, 2}, {3, 4}) -> {1, 2, 3, 4}
            s = set(product_tup[0])
            for i in range(1, len(product_tup)):
                s |= product_tup[i]

            # Minimalise, that is go through the merged_and_minimal_soln
            # and discard any supersets of this s, and if s is a superset
            # of any other set then continue (s is not minimal)
            is_path_set_minimal = True  # Assume path-set is minimal
            for other_s in merged_and_minimal_soln.copy():
                if s.issuperset(other_s):
                    is_path_set_minimal = False
                    break
                if s.issubset(other_s):
                    merged_and_minimal_soln.remove(other_s)

            # And add it to the merged_and_minimal_soln list
            if is_path_set_minimal:
                merged_and_minimal_soln.append(s)

    return merged_and_minimal_soln
