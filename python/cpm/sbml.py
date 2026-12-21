"""SBML models as ODE right-hand sides for :class:`cpm.OdeNetwork`.

Needs ``python-libsbml`` (``pip install python-libsbml``, or the ``sbml``
extra of this package).

The conversion:

* Function definitions and initial assignments are expanded by libsbml's own
  converters.
* Every species that is neither a boundary condition nor constant gets an
  equation: the sum over reactions of stoichiometry times kinetic law, divided
  by the size of the species' compartment. Species are read as concentrations
  (``initialConcentration``, or ``initialAmount`` over the compartment size).
* A rate rule ``dX/dt = f`` gives ``X`` an equation, whether it is a species or
  a parameter.
* Assignment rules are substituted into every expression that uses them.
* Parameters, compartment sizes and constant or boundary species become
  network parameters. Local parameters of a kinetic law are renamed
  ``<reaction>_<name>``.

Events, delays, algebraic rules, ``piecewise``, ``time`` and stochiometry that
changes over time are refused, so a model never runs with part of it missing.
"""

from __future__ import annotations

import os


def _libsbml():
    try:
        import libsbml
    except ImportError as e:
        raise ImportError("reading SBML needs python-libsbml: pip install python-libsbml") from e
    return libsbml


def ode_from_sbml(source: str) -> tuple[dict[str, tuple[float, str]], dict[str, float]]:
    """Read an SBML file or XML string; return ``(species, params)`` as
    :class:`cpm.OdeNetwork` takes them."""
    sb = _libsbml()
    if os.path.exists(source):
        doc = sb.readSBMLFromFile(source)
    else:
        doc = sb.readSBMLFromString(source)
    errors = [
        doc.getError(i).getMessage()
        for i in range(doc.getNumErrors())
        if doc.getError(i).getSeverity() >= sb.LIBSBML_SEV_ERROR
    ]
    if errors:
        raise ValueError("SBML could not be read: " + "; ".join(errors))
    for option in ("expandFunctionDefinitions", "expandInitialAssignments"):
        props = sb.ConversionProperties()
        props.addOption(option, True)
        if doc.convert(props) != sb.LIBSBML_OPERATION_SUCCESS:
            raise ValueError(f"SBML: libsbml could not {option}")
    model = doc.getModel()
    if model is None:
        raise ValueError("SBML: the document has no model")
    if model.getNumEvents():
        raise ValueError("SBML: events are not supported")

    params: dict[str, float] = {}
    for c in model.getListOfCompartments():
        params[c.getId()] = c.getSize() if c.isSetSize() else 1.0
    for p in model.getListOfParameters():
        params[p.getId()] = p.getValue()

    def size(compartment: str) -> float:
        return params.get(compartment, 1.0)

    initial: dict[str, float] = {}
    dynamic: list[str] = []
    for s in model.getListOfSpecies():
        sid = s.getId()
        if s.isSetInitialConcentration():
            value = s.getInitialConcentration()
        elif s.isSetInitialAmount():
            value = s.getInitialAmount() / size(s.getCompartment())
        else:
            value = 0.0
        if s.getBoundaryCondition() or s.getConstant():
            params[sid] = value
        else:
            initial[sid] = value
            dynamic.append(sid)

    assignments: dict[str, object] = {}
    rate_rules: dict[str, object] = {}
    for r in model.getListOfRules():
        if r.isAlgebraic():
            raise ValueError("SBML: algebraic rules are not supported")
        if r.isAssignment():
            assignments[r.getVariable()] = r.getMath().deepCopy()
        elif r.isRate():
            rate_rules[r.getVariable()] = r.getMath().deepCopy()
    # A variable set by an assignment rule is not a free parameter.
    for v in assignments:
        params.pop(v, None)

    def substitute(ast):
        # Assignment rules may refer to each other; substitute until none remain.
        for _ in range(len(assignments) + 1):
            names = _names(ast)
            hits = [v for v in assignments if v in names]
            if not hits:
                return ast
            for v in hits:
                ast.replaceArgument(v, assignments[v])
        raise ValueError("SBML: assignment rules refer to each other in a cycle")

    def text(ast) -> str:
        formula = sb.formulaToL3String(substitute(ast))
        for bad in ("piecewise", "delay", "time", "rateOf"):
            if _calls(ast, bad, sb):
                raise ValueError(f"SBML: {bad} is not supported (in {formula})")
        return formula

    terms: dict[str, list[str]] = {sid: [] for sid in dynamic}
    for rx in model.getListOfReactions():
        law = rx.getKineticLaw()
        if law is None or not law.isSetMath():
            raise ValueError(f"SBML: reaction {rx.getId()} has no kinetic law")
        ast = law.getMath().deepCopy()
        for lp in list(law.getListOfLocalParameters()) + list(law.getListOfParameters()):
            new = f"{rx.getId()}_{lp.getId()}"
            ast.renameSIdRefs(lp.getId(), new)
            params[new] = lp.getValue()
        rate = text(ast)
        for refs, sign in ((rx.getListOfReactants(), "-"), (rx.getListOfProducts(), "+")):
            for ref in refs:
                sid = ref.getSpecies()
                if sid not in terms:
                    continue
                if ref.isSetStoichiometryMath() or not ref.getConstant():
                    raise ValueError("SBML: stoichiometry that changes is not supported")
                k = ref.getStoichiometry() if ref.isSetStoichiometry() else 1.0
                vol = size(model.getSpecies(sid).getCompartment())
                terms[sid].append(f"{sign} ({k!r}) * ({rate}) / {vol!r}")

    for var, ast in rate_rules.items():
        if var in params and var not in initial:
            initial[var] = params.pop(var)
        terms[var] = [f"+ ({text(ast)})"]
        if var not in dynamic:
            dynamic.append(var)

    species = {sid: (initial[sid], " ".join(terms[sid]) or "0") for sid in dynamic}
    return species, params


def _names(ast) -> set[str]:
    out, stack = set(), [ast]
    while stack:
        node = stack.pop()
        if node.isName():
            out.add(node.getName())
        stack.extend(node.getChild(i) for i in range(node.getNumChildren()))
    return out


def _calls(ast, name: str, sb) -> bool:
    kinds = {
        "piecewise": sb.AST_FUNCTION_PIECEWISE,
        "delay": sb.AST_FUNCTION_DELAY,
        "time": sb.AST_NAME_TIME,
        "rateOf": getattr(sb, "AST_FUNCTION_RATE_OF", -1),
    }
    stack = [ast]
    while stack:
        node = stack.pop()
        if node.getType() == kinds[name]:
            return True
        stack.extend(node.getChild(i) for i in range(node.getNumChildren()))
    return False
