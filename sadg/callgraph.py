"""Auditable, conservative Dalvik call resolution without executing APK code.

The analysis uses the recovered class hierarchy and method-local, flow-insensitive
type/alias sets. It is not an Android lifecycle, reflection, or points-to engine.
Framework edges are a versioned set of potential dispatches, tied to a specific
invocation and its receiver/argument types rather than global callback names.
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache

EXTRACTOR_VERSION = "sadg-smali-hierarchy-v2"
CALL_RESOLUTION_PROFILE = "cha-local-types-framework-v1"

_SIGNATURE = re.compile(r"(L[^;\s]+;)->([^\s,]+\([^\s]*\)[^\s,]+)")
_REGISTER = re.compile(r"\b[vp]\d+\b")
_TYPE = re.compile(r"\[*L[^;\s]+;|\[+[ZBSCIJFD]|[ZBSCIJFD]")
_KNOWN_PARENTS = {
    "Ljava/lang/Thread;": ("Ljava/lang/Object;", "Ljava/lang/Runnable;"),
    "Ljava/util/concurrent/ExecutorService;": ("Ljava/util/concurrent/Executor;",),
    "Ljava/util/concurrent/AbstractExecutorService;": ("Ljava/util/concurrent/ExecutorService;",),
    "Ljava/util/concurrent/ThreadPoolExecutor;": ("Ljava/util/concurrent/AbstractExecutorService;",),
    "Ljava/util/concurrent/ScheduledExecutorService;": ("Ljava/util/concurrent/ExecutorService;",),
    "Ljava/util/concurrent/ScheduledThreadPoolExecutor;": (
        "Ljava/util/concurrent/ThreadPoolExecutor;", "Ljava/util/concurrent/ScheduledExecutorService;"),
    "Ljava/util/concurrent/ForkJoinPool;": ("Ljava/util/concurrent/AbstractExecutorService;",),
}


@dataclass
class MethodInfo:
    owner: str
    member: str
    flags: frozenset[str]
    body: dict | None
    locals_count: int | None = None
    registers_count: int | None = None

    @property
    def signature(self) -> str:
        return self.owner + "->" + self.member

    @property
    def virtual(self) -> bool:
        return not ({"static", "private"} & self.flags) and not self.member.startswith("<")


@dataclass
class ClassInfo:
    name: str
    superclass: str | None
    interfaces: tuple[str, ...]
    flags: frozenset[str]
    methods: dict[str, MethodInfo] = field(default_factory=dict)


def parameter_types(member: str) -> list[str]:
    return _TYPE.findall(member[member.index("(") + 1:member.index(")")])


def _reference(descriptor: str) -> bool:
    return descriptor.startswith(("L", "["))


def invocation(instruction: str, canonicalize=None) -> tuple[str, str, list[str]]:
    """Return opcode, declared target (or unsupported operand), argument words."""
    opcode = instruction.split()[0]
    match = _SIGNATURE.search(instruction)
    target = match.group(0) if match else instruction[len(opcode):].strip()
    braces = re.search(r"\{([^}]*)\}", instruction)
    registers: list[str] = []
    if braces:
        value = braces.group(1).strip()
        if ".." in value:
            first, last = (part.strip() for part in value.split("..", 1))
            if first[:1] != last[:1] and canonicalize is not None:
                first, last = canonicalize(first), canonicalize(last)
            if (re.fullmatch(r"[vp]\d+", first) and re.fullmatch(r"[vp]\d+", last)
                    and first[0] == last[0] and int(first[1:]) <= int(last[1:])):
                registers = [first[0] + str(i) for i in range(int(first[1:]), int(last[1:]) + 1)]
        elif value:
            registers = [part.strip() for part in value.split(",")]
    return opcode, target, registers


class ClassHierarchy:
    def __init__(self, classes: dict[str, ClassInfo]):
        self.classes = classes
        self.children: dict[str, set[str]] = defaultdict(set)
        for name in set(classes) | set(_KNOWN_PARENTS):
            for parent in self.parents(name):
                self.children[parent].add(name)
        # Instance-owned caches must not retain every previous APK hierarchy.
        self.subtype = lru_cache(maxsize=None)(self.subtype)
        self.candidates = lru_cache(maxsize=None)(self.candidates)
        self.lookup = lru_cache(maxsize=None)(self.lookup)

    def parents(self, name: str) -> tuple[str, ...]:
        item = self.classes.get(name)
        if item is not None:
            return ((item.superclass,) if item.superclass else ()) + item.interfaces
        return _KNOWN_PARENTS.get(name, ())

    def subtype(self, name: str, parent: str) -> bool:
        pending, seen = [name], set()
        while pending:
            current = pending.pop()
            if current == parent:
                return True
            if current not in seen:
                seen.add(current)
                pending.extend(self.parents(current))
        return False

    def candidates(self, descriptor: str, exact: bool) -> tuple[str, ...]:
        if exact:
            return (descriptor,)
        # Include an external bound: an unseen framework implementation can be
        # the runtime receiver. Recovered abstract/interface types have no body.
        result = {descriptor} if descriptor not in self.classes else set()
        pending, seen = [descriptor], set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            info = self.classes.get(name)
            if info and not ({"abstract", "interface"} & info.flags):
                result.add(name)
            pending.extend(self.children.get(name, ()))
        return tuple(sorted(result))

    def lookup(self, owner: str, member: str, virtual: bool = True) -> tuple[MethodInfo | None, str | None]:
        """Nearest class method; then maximally specific recovered default method.

        A declaration without a body stops lookup and never becomes a graph node.
        The second result is an unresolved external signature, not an FCG node.
        """
        current, seen, interface_roots, external = owner, set(), [], None
        while current and current not in seen:
            seen.add(current)
            info = self.classes.get(current)
            if info is None:
                external = current + "->" + member
                break
            method = info.methods.get(member)
            if method and (not virtual or method.virtual):
                return method, None
            interface_roots.extend(info.interfaces)
            current = info.superclass
        if virtual:
            defaults: dict[str, MethodInfo] = {}
            pending = list(interface_roots)
            while pending:
                name = pending.pop()
                if name in seen:
                    continue
                seen.add(name)
                info = self.classes.get(name)
                if info:
                    method = info.methods.get(member)
                    if method and method.virtual:
                        defaults[name] = method
                    pending.extend(info.interfaces)
            maximal = [method for name, method in defaults.items()
                       if not any(other != name and self.subtype(other, name) for other in defaults)]
            if len(maximal) == 1:
                return maximal[0], None
            if len(maximal) > 1:
                return None, None  # ambiguous defaults must not pick an arbitrary body
        return None, external


class LocalTypes:
    """Monotone local reference types and allocation aliases, including p/v aliases.

    Values are never killed, so branch alternatives and register reuse are merged.
    This can overapproximate a site; it cannot mistake the last textual assignment
    for the unique runtime receiver. No class labels or outcome information enter.
    """
    def __init__(self, method: MethodInfo):
        self.types: dict[str, set[tuple[str, bool]]] = defaultdict(set)
        self.objects: dict[str, set[str]] = defaultdict(set)
        params = parameter_types(method.member)
        words = (0 if "static" in method.flags else 1) + sum(2 if t in {"J", "D"} else 1 for t in params)
        self.local_count = method.locals_count
        if self.local_count is None and method.registers_count is not None:
            self.local_count = method.registers_count - words
        if self.local_count is not None and self.local_count < 0:
            raise ValueError(f"{method.signature}: register count is smaller than parameter words")
        offset = 0
        if "static" not in method.flags:
            self._seed("p0", method.owner, False, "parameter:0")
            offset = 1
        for descriptor in params:
            if _reference(descriptor):
                self._seed("p" + str(offset), descriptor, False, "parameter:" + str(offset))
            offset += 2 if descriptor in {"J", "D"} else 1
        instructions = [line for block in method.body["blocks"] for line in block] if method.body else []
        copies: dict[str, set[str]] = defaultdict(set)
        elements: dict[str, set[str]] = defaultdict(set)
        for index, line in enumerate(instructions):
            opcode = line.split()[0]
            regs = _REGISTER.findall(line.split("}", 1)[0])
            if opcode.startswith("move-object") and len(regs) >= 2:
                copies[self.canonical(regs[1])].add(self.canonical(regs[0]))
            elif opcode == "new-instance" and regs:
                descriptor = line.rsplit(",", 1)[-1].strip()
                self._seed(regs[0], descriptor, True, f"allocation:{index}")
            elif opcode == "check-cast" and regs:
                self.types[self.canonical(regs[0])].add((line.rsplit(",", 1)[-1].strip(), False))
            elif opcode == "new-array" and regs:
                self._seed(regs[0], line.rsplit(",", 1)[-1].strip(), True, f"allocation:{index}")
            elif opcode.startswith(("iget-object", "sget-object")) and regs:
                descriptor = line.rsplit(":", 1)[-1].strip()
                self._seed(regs[0], descriptor, False, f"field:{line.rsplit(',', 1)[-1].strip()}")
            elif opcode == "move-result-object" and regs and index:
                previous = instructions[index - 1]
                if previous.startswith("invoke-"):
                    _, target, _ = invocation(previous)
                    if _SIGNATURE.fullmatch(target):
                        descriptor = target.rsplit(")", 1)[-1]
                        if _reference(descriptor):
                            self._seed(regs[0], descriptor, False, f"result:{index - 1}")
                    else:
                        self._seed(regs[0], "?", False, f"result:{index - 1}")
                elif previous.startswith("filled-new-array"):
                    self._seed(regs[0], previous.rsplit(",", 1)[-1].strip(), True, f"allocation:{index - 1}")
                else:
                    self._seed(regs[0], "?", False, f"result:{index - 1}")
            elif opcode == "aget-object" and len(regs) >= 2:
                elements[self.canonical(regs[1])].add(self.canonical(regs[0]))
                self.objects[self.canonical(regs[0])].add(f"array-element:{index}")
            elif opcode == "move-exception" and regs:
                # Handler-specific exception types are not propagated here.
                self._seed(regs[0], "?", False, f"exception:{index}")
            elif opcode == "const-class" and regs:
                self._seed(regs[0], "Ljava/lang/Class;", True, f"class:{index}")
            elif opcode.startswith("const-string") and regs:
                self._seed(regs[0], "Ljava/lang/String;", True, f"string:{index}")
        pending = deque(set(self.types) | set(self.objects))
        queued = set(pending)
        while pending:
            source = pending.popleft()
            queued.discard(source)
            for destination in copies.get(source, ()):
                before = (len(self.types[destination]), len(self.objects[destination]))
                self.types[destination].update(self.types[source])
                self.objects[destination].update(self.objects[source])
                if before != (len(self.types[destination]), len(self.objects[destination])) and destination not in queued:
                    pending.append(destination)
                    queued.add(destination)
            for destination in elements.get(source, ()):
                before = len(self.types[destination])
                # aget-object may overwrite its own array register. Materialize
                # a snapshot before adding facts; cyclic array loads only strip
                # dimensions from this finite descriptor set, so they terminate.
                source_types = tuple(self.types[source])
                self.types[destination].update({(descriptor[1:], False) for descriptor, _ in source_types
                                                if descriptor.startswith("[") and _reference(descriptor[1:])})
                if any(descriptor == "?" for descriptor, _ in source_types):
                    self.types[destination].add(("?", False))
                if before != len(self.types[destination]) and destination not in queued:
                    pending.append(destination)
                    queued.add(destination)

    def canonical(self, register: str) -> str:
        if register.startswith("p") and self.local_count is not None:
            return "v" + str(self.local_count + int(register[1:]))
        return register

    def _seed(self, register: str, descriptor: str, exact: bool, origin: str) -> None:
        register = self.canonical(register)
        self.types[register].add((descriptor, exact))
        self.objects[register].add(origin)

    def facts(self, register: str) -> set[tuple[str, bool]]:
        return self.types.get(self.canonical(register), set())

    def origins(self, register: str) -> set[str]:
        return self.objects.get(self.canonical(register), set())


def _receivers(hierarchy: ClassHierarchy, facts: set[tuple[str, bool]], owner: str,
               *, fallback: bool) -> tuple[str, ...]:
    result = set()
    for descriptor, exact in facts:
        for candidate in hierarchy.candidates(descriptor, exact):
            if hierarchy.subtype(candidate, owner):
                result.add(candidate)
    if fallback and (not facts or any(descriptor == "?" for descriptor, _ in facts)):
        result.update(hierarchy.candidates(owner, False))
    return tuple(sorted(result))


def _add_target(record: dict, method: MethodInfo | None, external: str | None, rule: str) -> None:
    if method is not None:
        if method.body is not None and not ({"abstract", "native"} & method.flags):
            item = {"target": method.signature, "rule": rule}
            if item not in record["resolutions"]:
                record["resolutions"].append(item)
        else:
            record["external_targets"].append(method.signature)
            record["unresolved_reasons"].append("bodyless-declaration:" + method.signature)
    elif external:
        record["external_targets"].append(external)
    else:
        record["unresolved_reasons"].append("unresolved-or-ambiguous:" + rule)


def _callback(hierarchy: ClassHierarchy, local: LocalTypes, record: dict, register: str,
              contract: str, member: str, rule: str) -> None:
    facts = local.facts(register)
    candidates = _receivers(hierarchy, facts, contract, fallback=False)
    if any(descriptor == "?" for descriptor, _ in facts):
        record["unresolved_reasons"].append(rule + ":partially-unknown-callback-type")
    if not candidates:
        record["unresolved_reasons"].append(rule + ":unknown-callback-type")
    for candidate in candidates:
        method, external = hierarchy.lookup(candidate, member)
        _add_target(record, method, external, rule)


def _framework(hierarchy: ClassHierarchy, local: LocalTypes, record: dict, owner: str,
               member: str, registers: list[str], thread_targets: dict[str, set[str]]) -> None:
    kind = record["opcode"].split("/")[0]
    if not registers or kind not in {"invoke-virtual", "invoke-interface", "invoke-super"}:
        return
    # A recovered overriding implementation is handled through its ordinary
    # body. Do not assume an arbitrary user-defined post/execute/start schedules.
    candidates = _receivers(hierarchy, local.facts(registers[0]), owner, fallback=True)
    eligible = []
    for candidate in candidates:
        implementation, _ = hierarchy.lookup(owner if kind == "invoke-super" else candidate, member)
        if implementation is None:
            eligible.append(candidate)
    if not eligible:
        return
    if member == "start()V" and hierarchy.subtype(owner, "Ljava/lang/Thread;"):
        for candidate in eligible:
            run, external = hierarchy.lookup(candidate, "run()V")
            if run is not None:
                _add_target(record, run, external, "framework:Thread.start->run")
            else:
                found = False
                for origin in local.origins(registers[0]):
                    for register in thread_targets.get(origin, ()):
                        found = True
                        _callback(hierarchy, local, record, register, "Ljava/lang/Runnable;", "run()V",
                                  "framework:Thread.start->constructor-Runnable.run")
                if not found:
                    record["unresolved_reasons"].append("framework:Thread.start:unknown-constructor-target")
        return
    rule, contract, callback = None, "Ljava/lang/Runnable;", "run()V"
    if hierarchy.subtype(owner, "Ljava/util/concurrent/Executor;") and member == "execute(Ljava/lang/Runnable;)V":
        rule = "framework:Executor.execute->Runnable.run"
    elif hierarchy.subtype(owner, "Ljava/util/concurrent/ExecutorService;") and member in {
            "submit(Ljava/lang/Runnable;)Ljava/util/concurrent/Future;",
            "submit(Ljava/lang/Runnable;Ljava/lang/Object;)Ljava/util/concurrent/Future;"}:
        rule = "framework:ExecutorService.submit->Runnable.run"
    elif hierarchy.subtype(owner, "Ljava/util/concurrent/ExecutorService;") and member == "submit(Ljava/util/concurrent/Callable;)Ljava/util/concurrent/Future;":
        rule, contract, callback = "framework:ExecutorService.submit->Callable.call", "Ljava/util/concurrent/Callable;", "call()Ljava/lang/Object;"
    elif hierarchy.subtype(owner, "Landroid/os/Handler;") and member in {
            "post(Ljava/lang/Runnable;)Z", "postDelayed(Ljava/lang/Runnable;J)Z",
            "postAtTime(Ljava/lang/Runnable;J)Z", "postAtTime(Ljava/lang/Runnable;Ljava/lang/Object;J)Z",
            "postAtFrontOfQueue(Ljava/lang/Runnable;)Z"}:
        rule = "framework:Handler.post->Runnable.run"
    elif hierarchy.subtype(owner, "Landroid/view/View;") and member in {
            "post(Ljava/lang/Runnable;)Z", "postDelayed(Ljava/lang/Runnable;J)Z"}:
        rule = "framework:View.post->Runnable.run"
    elif hierarchy.subtype(owner, "Landroid/app/Activity;") and member == "runOnUiThread(Ljava/lang/Runnable;)V":
        rule = "framework:Activity.runOnUiThread->Runnable.run"
    if rule and len(registers) > 1:
        _callback(hierarchy, local, record, registers[1], contract, callback, rule)


def resolve_calls(classes: dict[str, ClassInfo]) -> list[dict]:
    """Resolve all invoke instructions, retaining sites even when not resolvable."""
    hierarchy = ClassHierarchy(classes)
    records = []
    for source in sorted((method for info in classes.values() for method in info.methods.values()
                          if method.body is not None), key=lambda method: method.signature):
        local = LocalTypes(source)
        instructions = [line for block in source.body["blocks"] for line in block]
        sites = [(index, *invocation(line, local.canonical)) for index, line in enumerate(instructions) if line.startswith("invoke-")]
        thread_targets: dict[str, set[str]] = defaultdict(set)
        for _, opcode, target, registers in sites:
            match = _SIGNATURE.fullmatch(target)
            if opcode.startswith("invoke-direct") and match and registers:
                owner, member = match.groups()
                if owner == "Ljava/lang/Thread;" and member.startswith("<init>("):
                    offset = 1
                    for descriptor in parameter_types(member):
                        if descriptor == "Ljava/lang/Runnable;" and offset < len(registers):
                            for origin in local.origins(registers[0]):
                                thread_targets[origin].add(registers[offset])
                        offset += 2 if descriptor in {"J", "D"} else 1
        for index, opcode, target, registers in sites:
            record = {"source": source.signature, "site_id": source.signature + f"@instruction:{index}",
                      "instruction_index": index, "opcode": opcode, "declared_target": target,
                      "registers": registers, "resolutions": [], "external_targets": [], "unresolved_reasons": []}
            match = _SIGNATURE.fullmatch(target)
            kind = opcode.split("/")[0]
            if not match or kind not in {"invoke-static", "invoke-direct", "invoke-super", "invoke-virtual", "invoke-interface"}:
                record["unresolved_reasons"].append("unsupported-invoke-kind-or-signature")
            else:
                owner, member = match.groups()
                expected_words = sum(2 if descriptor in {"J", "D"} else 1 for descriptor in parameter_types(member))
                expected_words += int(kind != "invoke-static")
                if len(registers) != expected_words or any(not re.fullmatch(r"[vp]\d+", reg) for reg in registers):
                    record["unresolved_reasons"].append("invoke-register-word-count-mismatch")
                    records.append(record)
                    continue
                if kind == "invoke-static":
                    method, external = hierarchy.lookup(owner, member, False)
                    if method is not None and "static" not in method.flags:
                        record["unresolved_reasons"].append("invoke-static-target-is-not-static")
                    else:
                        _add_target(record, method, external, "dalvik:static-hierarchy")
                elif kind == "invoke-direct":
                    info = classes.get(owner)
                    method = info.methods.get(member) if info else None
                    if method is not None and ("static" in method.flags or not ("private" in method.flags or member.startswith("<init>("))):
                        record["unresolved_reasons"].append("invoke-direct-target-is-not-private-or-constructor")
                    else:
                        _add_target(record, method, target if info is None else None, "dalvik:direct-declaration")
                elif kind == "invoke-super":
                    info = classes[source.owner]
                    target_info = classes.get(owner)
                    if target_info and "interface" in target_info.flags and hierarchy.subtype(source.owner, owner):
                        method, external = hierarchy.lookup(owner, member)
                        _add_target(record, method, external, "dalvik:super-interface")
                    elif info.superclass and hierarchy.subtype(info.superclass, owner):
                        method, external = hierarchy.lookup(info.superclass, member)
                        _add_target(record, method, external, "dalvik:super-class")
                        if method is None and external:
                            _framework(hierarchy, local, record, external.split("->", 1)[0], member, registers, thread_targets)
                    else:
                        record["unresolved_reasons"].append("invoke-super-owner-is-not-an-ancestor")
                else:
                    facts = local.facts(registers[0]) if registers else set()
                    if any(descriptor == "?" for descriptor, _ in facts):
                        record["unresolved_reasons"].append("unknown-receiver-type-uses-declared-hierarchy")
                    candidates = _receivers(hierarchy, facts, owner, fallback=True)
                    if not candidates:
                        record["unresolved_reasons"].append("no-compatible-receiver-type")
                    for candidate in candidates:
                        method, external = hierarchy.lookup(candidate, member)
                        _add_target(record, method, external, "dalvik:virtual-type-hierarchy")
                    _framework(hierarchy, local, record, owner, member, registers, thread_targets)
                # A declared API is also a resolvable symbolic reference even
                # when its implementation is external or virtual dispatch adds
                # more precise recovered targets.
                if owner not in classes:
                    record["external_targets"].append(target)
            record["resolutions"].sort(key=lambda item: (item["target"], item["rule"]))
            record["external_targets"] = sorted(set(record["external_targets"]))
            record["unresolved_reasons"] = sorted(set(record["unresolved_reasons"]))
            records.append(record)
    return records
