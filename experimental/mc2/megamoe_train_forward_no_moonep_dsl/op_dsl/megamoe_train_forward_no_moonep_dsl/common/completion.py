"""Verify and adapt shared-output publication in the Native MIX kernel."""

import re


def _workspace_root(before, cube, after, kernel):
    # Canonical Host slots follow the two public launch signatures (the W8
    # projections each carry one additional scale tensor). Bind the real
    # launch operand to its formal parameter instead of trusting GM numbering.
    slot = {"FixedOwnerForward": 9, "W16Forward": 7}[kernel]
    tensor = "KernelArgTensor_uint8_t_1d_Device_s_s"
    entry = rf"kernel_{re.escape(kernel)}_\w+"
    signatures = list(
        re.finditer(rf"__global__ __aicore__ void ({entry})\(([^()]*)\)\s*\{{", before)
    )
    if len(signatures) != 1:
        raise RuntimeError("unrecognized workspace kernel signature")
    (signature,) = signatures
    launches = re.findall(rf"\b{signature[1]}<<<[^<>]+>>>\(([^;]+)\);", after)
    if len(launches) != 1:
        raise RuntimeError("unrecognized workspace kernel launch")
    expected = f"cannbotdsl_pack_{tensor}(__cannbotdsl_frame->slot{slot})"
    actual = [arg.strip() for arg in launches[0].split(",")]
    formal = [arg.strip() for arg in signature[2].split(",")]
    if len(actual) != len(formal) or actual.count(expected) != 1:
        raise RuntimeError("workspace Host slot missing or ambiguous")
    param = re.fullmatch(rf"{tensor} (\w+)", formal[actual.index(expected)])
    if param:
        roots = re.findall(
            rf"__gm__ uint8_t\* (\w+) = {param[1]}\.ptr;", before[signature.end() :]
        )
        if len(roots) == 1:
            (root,) = roots
            kernel_body = before[signature.end() :] + cube
            if len(re.findall(rf"\b{root}\s*=(?!=)", kernel_body)) == 1:
                return root
    raise RuntimeError("unresolved workspace parameter")


def native_shared_completion(source, shared_ready_offset, kernel):
    """Prove both completion increments target this layout's shared GM table."""
    partition = "if ASCEND_IS_AIC {"
    vector = "if ASCEND_IS_AIV {"
    if f"kernel_{kernel}_" not in source:
        return source, 0
    if source.count(partition) != 1 or source.count(vector) != 1:
        raise RuntimeError("review mixed TrainingForward partitions")
    before, cube = source.split(partition)
    cube, after = cube.split(vector)
    workspace = _workspace_root(before, cube, after, kernel)
    op = "__asc_aicore::asc_atomic_add"
    ident = r"[A-Za-z_]\w*"
    calls = list(re.finditer(rf"{op}\(\s*({ident})\s*,\s*1\s*\)", cube))
    if not 1 <= len(calls) <= 2 or cube.count(op + "(") != len(calls):
        raise RuntimeError("review shared output completion operations")
    # Resolve temporaries from this Cube function. Every listed address is an
    # int32 GM pointer. The row index may include a dynamic shared-expert slice.
    definitions = {}
    for match in re.finditer(
        rf"(?:__gm__ int32_t\*|int64_t) ({ident}) = ([^;]+);", cube
    ):
        definitions.setdefault(match[1], []).append(match)

    def definition(name, use):
        candidates = definitions.get(name, [])
        if len(candidates) != 1 or candidates[0].end() > use:
            raise RuntimeError("unresolved shared output-ready pointer definition")
        if len(re.findall(rf"\b{re.escape(name)}\s*=(?!=)", cube[:use])) != 1:
            raise RuntimeError("reassigned shared output-ready pointer")
        return candidates[0]

    observed = set()
    for call in calls:
        # A store may become visible only after this tile's real FIX completion.
        pipe_wait = list(
            re.finditer(
                r"asc_sync_wait\(PIPE_FIX,\s*PIPE_S,\s*(\w+)\);", cube[: call.start()]
            )
        )
        if not pipe_wait:
            raise RuntimeError(
                "missing FIX completion before shared output publication"
            )
        fence = pipe_wait[-1]
        after_wait = cube[fence.end() : call.start()]
        if re.search(r"\basc_\w+\s*\(|[{}]", after_wait):
            raise RuntimeError(
                "shared output publication crosses a pipe operation or control boundary"
            )
        # The borrowed prefix signals and consumes its event at this tile.
        # The regular suffix consumes the preceding iteration's event. Its
        # final sentinel consumes the last armed event before leaving the phase.
        entity = re.escape(fence.group(1))
        signal = rf"asc_sync_notify\(PIPE_FIX,\s*PIPE_S,\s*{entity}\);"
        wait = rf"asc_sync_wait\(PIPE_FIX,\s*PIPE_S,\s*{entity}\);"
        sequence = [
            m.group(1)
            for m in re.finditer(
                rf"asc_sync_(notify|wait)\(PIPE_FIX,\s*PIPE_S,\s*{entity}\);", cube
            )
        ]
        if sequence not in (
            ["notify", "wait"],
            ["wait", "notify"],
            ["notify", "wait", "wait", "notify"],
        ):
            raise RuntimeError("unpaired shared output FIX event")
        prior_signal = re.search(signal + r"\s*$", cube[: fence.start()])
        if not prior_signal and not re.search(signal, cube[call.end() :]):
            raise RuntimeError(
                "completion has neither its synchronous nor loop-carried FIX generation"
            )
        ptr = call.group(1)
        chain = set()
        use = call.start()
        while ptr not in chain:
            chain.add(ptr)
            assignment = definition(ptr, use)
            value, use = assignment[2], assignment.start()
            array = re.fullmatch(
                rf"\(__gm__ int32_t\*\)\(&({ident})\[(?:{ident}|\d+)\]\)", value
            )
            if array:
                ptr = array.group(1)
                continue
            address = re.fullmatch(
                rf"\(__gm__ int32_t\*\)\(uintptr_t\)\(uint64_t\)\(({ident})\)", value
            )
            if address:
                root = rf"reinterpret_cast<uint64_t>\({re.escape(workspace)}\)"
                base = re.fullmatch(
                    rf"\(int64_t\)\(\(uint64_t\)({root}) \+ \(uint64_t\)(\d+)\)",
                    definition(address[1], use)[2],
                )
                if base and int(base.group(2)) == shared_ready_offset:
                    observed.add((ptr, base.group(1)))
                    break
            raise RuntimeError("AIC completion outside the shared output-ready table")
        else:
            raise RuntimeError("unresolved shared output-ready pointer")
    if len(observed) != 1:
        raise RuntimeError("AIC completions must share a single GM table base")
    cube, count = re.subn(
        rf"{op}\(\s*({ident})\s*,\s*1\s*\)",
        r"__builtin_cce_atom_add_G_s32(\1, 1, 0)",
        cube,
    )
    return before + partition + cube + vector + after, count
