"""자동 미분 엔진: 계산 그래프를 위상 정렬한 뒤 역순으로 각 노드의 _backward를 호출한다."""

import numpy as np


def _topological_order(root):
    visited = set()
    order = []

    def dfs(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        for parent in node._prev:
            dfs(parent)
        order.append(node)

    dfs(root)
    return order


def run_backward(root, grad=None):
    if grad is None:
        if root.data.shape != ():
            raise ValueError("스칼라가 아닌 텐서는 초기 grad를 명시해야 한다.")
        grad = np.ones_like(root.data)
    else:
        grad = np.asarray(grad, dtype=np.float64)

    order = _topological_order(root)

    for node in order:
        node.grad = None
    root.grad = grad

    for node in reversed(order):
        node._backward()
