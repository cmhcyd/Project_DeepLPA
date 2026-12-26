"""Safe scalar-array expressions and composable event selections."""
import ast
import operator
import numpy as np

_FUNCTIONS = {name: getattr(np, name) for name in ('abs', 'sqrt', 'log', 'log1p', 'exp', 'clip', 'sin', 'cos', 'arctan2', 'hypot')}
_FUNCTIONS['atan2'] = _FUNCTIONS.pop('arctan2')
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Eq: operator.eq, ast.NotEq: operator.ne}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Invert: operator.invert}


def _expression(expr):
    if not isinstance(expr, str) or not expr:
        raise ValueError('expression must be a nonempty string')
    try:
        root = ast.parse(expr, mode='eval').body
    except SyntaxError as error:
        raise ValueError('invalid expression') from error
    variables = set()
    def visit(node):
        if isinstance(node, ast.Name):
            variables.add(node.id)
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if (type(node.value) is int and node.value.bit_length() > 64) or not np.isfinite(node.value):
                raise ValueError('non-finite constant')
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            visit(node.left); visit(node.right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            visit(node.operand)
        elif isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            visit(node.left)
            for item in node.comparators: visit(item)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
            if len(node.args) != {'clip': 3, 'atan2': 2, 'hypot': 2}.get(node.func.id, 1):
                raise ValueError('invalid function arity')
            for arg in node.args: visit(arg)
        else:
            raise ValueError(f'unsupported expression element: {type(node).__name__}')
    visit(root)
    return root, variables


def extract_expression_variables(expr):
    return _expression(expr)[1]


def evaluate_expression(expr, arrays, *, float_arithmetic=False):
    root, variables = _expression(expr)
    missing = variables - arrays.keys()
    if missing:
        raise ValueError(f'missing expression variables: {sorted(missing)}')
    def number(node):
        value = execute(node)
        return np.asarray(value, dtype=float) if float_arithmetic else value
    def execute(node):
        if isinstance(node, ast.Name): return np.asarray(arrays[node.id])
        if isinstance(node, ast.Constant): return np.asarray(node.value)
        if isinstance(node, ast.BinOp):
            operand = execute if isinstance(node.op, (ast.BitAnd, ast.BitOr)) else number
            return _BINARY[type(node.op)](operand(node.left), operand(node.right))
        if isinstance(node, ast.UnaryOp):
            operand = execute if isinstance(node.op, ast.Invert) else number
            return _UNARY[type(node.op)](operand(node.operand))
        if isinstance(node, ast.Call): return _FUNCTIONS[node.func.id](*(number(x) for x in node.args))
        left = execute(node.left)
        result = True
        for op, child in zip(node.ops, node.comparators):
            right = execute(child); result = np.logical_and(result, _COMPARE[type(op)](left, right)); left = right
        return result
    with np.errstate(all='ignore'):
        return execute(root)


def selection_variables(spec):
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError('selection must contain exactly one operator')
    kind, value = next(iter(spec.items()))
    if kind == 'expr': return extract_expression_variables(value)
    if kind in ('window', 'sidebands'):
        key = 'range' if kind == 'window' else 'ranges'
        if (not isinstance(value, dict) or set(value) - {'var', key, 'closed'}
                or not isinstance(value.get('var'), str) or not value['var'].strip()
                or value.get('closed', 'both') not in ('both', 'left', 'right', 'neither')):
            raise ValueError(f'invalid {kind} definition')
        ranges = [value.get(key)] if kind == 'window' else value.get(key)
        if not isinstance(ranges, list) or not ranges:
            raise ValueError('expected nonempty interval list')
        for bounds in ranges:
            if (not isinstance(bounds, list) or len(bounds) != 2 or
                    any(type(x) not in (int, float) or not np.isfinite(x) for x in bounds)
                    or bounds[0] >= bounds[1]):
                raise ValueError('invalid interval')
        return {value['var']}
    if kind == 'box':
        if not isinstance(value, dict) or not value:
            raise ValueError('box requires named intervals')
        for name, bounds in value.items():
            interval = bounds if isinstance(bounds, dict) else {'range': bounds}
            if 'var' in interval:
                raise ValueError('unexpected box variable override')
            selection_variables({'window': {'var': name, **interval}})
        return set(value)
    if kind in ('all', 'any'):
        if not isinstance(value, list) or not value: raise ValueError(f'{kind} requires a nonempty list')
        return set().union(*(selection_variables(item) for item in value))
    if kind == 'not': return selection_variables(value)
    raise ValueError(f'unknown selection operator: {kind}')


def evaluate_selection(spec, arrays):
    variables = selection_variables(spec)
    missing = variables - arrays.keys()
    if missing: raise ValueError(f'missing selection variables: {sorted(missing)}')
    if not arrays: raise ValueError('selection requires arrays')
    n = len(next(iter(arrays.values())))
    for name in variables:
        values = np.asarray(arrays[name])
        if values.ndim != 1 or len(values) != n or values.dtype.kind not in 'iufb':
            raise ValueError(f'selection variable {name} must be a scalar numeric array')
    def window(values, definition):
        lo, hi = definition['range']
        if not np.isfinite([lo, hi]).all() or not lo < hi: raise ValueError('window bounds must be finite and increasing')
        closed = definition.get('closed', 'both')
        if closed not in ('both', 'left', 'right', 'neither'): raise ValueError('invalid window boundary')
        return ((values >= lo) if closed in ('both', 'left') else (values > lo)) & ((values <= hi) if closed in ('both', 'right') else (values < hi))
    def apply(node):
        kind, value = next(iter(node.items()))
        if kind == 'expr':
            result = np.asarray(evaluate_expression(value, arrays))
            if result.dtype.kind != 'b': raise ValueError('selection expression must be boolean')
            return np.broadcast_to(result, (n,))
        if kind == 'window': return window(np.asarray(arrays[value['var']]), value)
        if kind == 'sidebands':
            return np.logical_or.reduce([window(np.asarray(arrays[value['var']]), {'range': bounds, 'closed': value.get('closed', 'both')}) for bounds in value['ranges']])
        if kind == 'box': return np.logical_and.reduce([window(np.asarray(arrays[name]), bounds if isinstance(bounds, dict) else {'range': bounds}) for name, bounds in value.items()])
        if kind == 'all': return np.logical_and.reduce([apply(item) for item in value])
        if kind == 'any': return np.logical_or.reduce([apply(item) for item in value])
        return np.logical_not(apply(value))
    result = np.array(apply(spec), dtype=bool, copy=True)
    for name in variables: result &= np.isfinite(np.asarray(arrays[name]))
    return result


def validate_branch_roles(feature_vars, label_vars, protected_vars, observer_vars):
    overlap = set(feature_vars) & (set(label_vars) | set(protected_vars))
    if overlap: raise ValueError(f'features overlap label/protected variables: {sorted(overlap)}')
