import pytest

from sadg.data import graph_from_dict, load_graph, save_graph
from sadg.extract import extract_smali, parse_smali_file


def write_class(root, name, *, parent="Ljava/lang/Object;", interfaces=(), flags="public", methods="", dex="smali"):
    path = root / dex / (name[1:-1] + ".smali")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f".class {flags} {name}\n.super {parent}\n" +
                    "".join(f".implements {item}\n" for item in interfaces) + methods, encoding="utf-8")
    return path


def method(name="run()V", body="return-void", flags="public", registers=".locals 3"):
    return f".method {flags} {name}\n{registers}\n{body}\n.end method\n"


def extract(root, taxonomy=None):
    return extract_smali(root, "fixture", 0, taxonomy or {"Landroid/Test;->sensitive()V"})


def calls(graph, source=None):
    return {(item["source"], item["target"]): item["count"] for item in graph["calls"]
            if source is None or item["source"] == source}


def test_virtual_exact_allocation_uses_override_not_every_same_named_method(tmp_path):
    write_class(tmp_path, "LBase;", methods=method())
    write_class(tmp_path, "LChild;", parent="LBase;", methods=method(), dex="smali_classes2")
    write_class(tmp_path, "LOther;", methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main()V", """
new-instance v0, LChild;
invoke-virtual {v0}, LBase;->run()V
return-void
""", flags="public static"))
    graph = extract(tmp_path)
    assert calls(graph) == {("LCaller;->main()V", "LChild;->run()V"): 1}


def test_static_inheritance_direct_private_and_super_dispatch(tmp_path):
    write_class(tmp_path, "LBase;", methods=method("helper()V", flags="public static") + method())
    write_class(tmp_path, "LChild;", parent="LBase;", methods=method() + method("secret()V", flags="private") + method(
        "main()V", """
invoke-static {}, LChild;->helper()V
invoke-super {p0}, LBase;->run()V
invoke-direct {p0}, LChild;->secret()V
return-void
"""))
    assert calls(extract(tmp_path), "LChild;->main()V") == {
        ("LChild;->main()V", "LBase;->helper()V"): 1,
        ("LChild;->main()V", "LBase;->run()V"): 1,
        ("LChild;->main()V", "LChild;->secret()V"): 1,
    }


def test_bodyless_native_abstract_excluded_and_invalid_invoke_kind_does_not_gain_edge(tmp_path):
    write_class(tmp_path, "LBase;", methods=method("nativeCall()V", "", "public native") +
                method("missing()V", "", "public abstract") + method("instanceCall()V"))
    write_class(tmp_path, "LCaller;", methods=method("main(LBase;)V", """
invoke-virtual {p0}, LBase;->nativeCall()V
invoke-virtual {p0}, LBase;->missing()V
invoke-static {}, LBase;->instanceCall()V
invoke-direct {p0}, LBase;->instanceCall()V
return-void
""", "public static"))
    graph = extract(tmp_path)
    assert not calls(graph)
    assert len(graph["functions"]) == 2
    assert all(site["unresolved_reasons"] for site in graph["call_sites"])


def test_parameter_v_alias_and_interface_hierarchy(tmp_path):
    write_class(tmp_path, "LTask;", flags="public interface abstract", methods=method("run()V", "", "public abstract"))
    write_class(tmp_path, "LA;", interfaces=("LTask;",), methods=method())
    write_class(tmp_path, "LB;", interfaces=("LTask;",), methods=method())
    write_class(tmp_path, "LUnrelated;", methods=method())
    path = write_class(tmp_path, "LCaller;", methods=method("main(JLTask;)V", """
invoke-interface {v3}, LTask;->run()V
return-void
""", "public static", ".registers 4"))
    graph = extract(tmp_path)
    assert calls(graph) == {("LCaller;->main(JLTask;)V", "LA;->run()V"): 1,
                            ("LCaller;->main(JLTask;)V", "LB;->run()V"): 1}
    assert parse_smali_file(path)[0]["register_aliases"] == {"p0": "v1", "p1": "v2", "p2": "v3"}


def test_branch_join_keeps_both_receiver_types_and_site_counts_deduplicate(tmp_path):
    write_class(tmp_path, "LBase;", methods=method())
    write_class(tmp_path, "LA;", parent="LBase;")  # inherits the same body
    write_class(tmp_path, "LB;", parent="LBase;")
    write_class(tmp_path, "LCaller;", methods=method("main(I)V", """
if-eqz p0, :other
new-instance v0, LA;
goto :join
:other
new-instance v0, LB;
:join
move-object v1, v0
invoke-virtual {v1}, LBase;->run()V
invoke-virtual {v1}, LBase;->run()V
return-void
""", "public static"))
    graph = extract(tmp_path)
    assert calls(graph) == {("LCaller;->main(I)V", "LBase;->run()V"): 2}
    assert len(graph["call_sites"]) == 2
    assert all(len(site["resolutions"]) == 1 for site in graph["call_sites"])


@pytest.mark.parametrize("receiver,signature", [
    ("Landroid/os/Handler;", "post(Ljava/lang/Runnable;)Z"),
    ("Landroid/view/View;", "postDelayed(Ljava/lang/Runnable;J)Z"),
    ("Landroid/app/Activity;", "runOnUiThread(Ljava/lang/Runnable;)V"),
    ("Ljava/util/concurrent/Executor;", "execute(Ljava/lang/Runnable;)V"),
    ("Ljava/util/concurrent/ExecutorService;", "submit(Ljava/lang/Runnable;)Ljava/util/concurrent/Future;"),
])
def test_framework_dispatch_uses_argument_type_not_all_runnables(tmp_path, receiver, signature):
    write_class(tmp_path, "LUsed;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LUnused;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    arguments = "p0, v1, v2, v3" if ";J)" in signature else "p0, v1"
    invoke_kind = "invoke-interface" if "concurrent/Executor" in receiver else "invoke-virtual"
    write_class(tmp_path, "LCaller;", methods=method("main(" + receiver + ")V", f"""
new-instance v0, LUsed;
move-object v1, v0
invoke-{invoke_kind.removeprefix('invoke-')} {{{arguments}}}, {receiver}->{signature}
return-void
""", "public static", ".locals 4"))
    graph = extract(tmp_path)
    assert calls(graph) == {("LCaller;->main(" + receiver + ")V", "LUsed;->run()V"): 1}
    assert graph["call_sites"][0]["resolutions"][0]["rule"].startswith("framework:")


def test_framework_override_is_not_mistaken_for_sdk_dispatch(tmp_path):
    write_class(tmp_path, "LTask;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LCustomView;", parent="Landroid/view/View;",
                methods=method("post(Ljava/lang/Runnable;)Z", "const/4 v0, 0x0\nreturn v0"))
    write_class(tmp_path, "LCaller;", methods=method("main()V", """
new-instance v0, LCustomView;
new-instance v1, LTask;
invoke-virtual {v0, v1}, Landroid/view/View;->post(Ljava/lang/Runnable;)Z
return-void
""", "public static"))
    assert calls(extract(tmp_path)) == {("LCaller;->main()V", "LCustomView;->post(Ljava/lang/Runnable;)Z"): 1}


def test_thread_start_follows_subclass_run_and_constructor_runnable_alias(tmp_path):
    write_class(tmp_path, "LWorker;", parent="Ljava/lang/Thread;", methods=method())
    write_class(tmp_path, "LUsed;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LUnused;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main()V", """
new-instance v0, LWorker;
invoke-virtual {v0}, Ljava/lang/Thread;->start()V
new-instance v1, Ljava/lang/Thread;
new-instance v2, LUsed;
invoke-direct {v1, v2}, Ljava/lang/Thread;-><init>(Ljava/lang/Runnable;)V
move-object v0, v1
invoke-virtual {v0}, Ljava/lang/Thread;->start()V
return-void
""", "public static"))
    graph = extract(tmp_path)
    # Flow-insensitive reuse of v0 conservatively joins both receivers at both
    # starts, but an unrelated Runnable does not become a possible target.
    assert calls(graph) == {("LCaller;->main()V", "LWorker;->run()V"): 2,
                            ("LCaller;->main()V", "LUsed;->run()V"): 2}


def test_resolved_inherited_signature_marks_sensitive_caller(tmp_path):
    write_class(tmp_path, "LApiChild;", parent="Landroid/SensitiveBase;")
    write_class(tmp_path, "LCaller;", methods=method("main(LApiChild;)V", """
invoke-virtual {p0}, LApiChild;->sensitive()V
return-void
""", "public static"))
    graph = extract(tmp_path, {"Landroid/SensitiveBase;->sensitive()V"})
    assert graph["functions"][0]["sensitive"]
    assert graph["call_sites"][0]["external_targets"] == ["Landroid/SensitiveBase;->sensitive()V"]


def test_unknown_callback_and_polymorphic_invocation_remain_auditable(tmp_path):
    write_class(tmp_path, "LCaller;", methods=method("main(Landroid/os/Handler;)V", """
const/4 v0, 0x0
invoke-virtual {p0, v0}, Landroid/os/Handler;->post(Ljava/lang/Runnable;)Z
invoke-polymorphic {v1, v2}, Ljava/lang/invoke/MethodHandle;->invoke([Ljava/lang/Object;)Ljava/lang/Object;, ()V
return-void
""", "public static"))
    graph = extract(tmp_path)
    assert not calls(graph)
    assert len(graph["call_sites"]) == 2
    assert any("unknown-callback-type" in reason for reason in graph["call_sites"][0]["unresolved_reasons"])
    assert graph["call_sites"][1]["unresolved_reasons"] == ["unsupported-invoke-kind-or-signature"]


def test_move_result_object_and_cast_provide_conservative_receiver_bounds(tmp_path):
    write_class(tmp_path, "LTask;", flags="public interface abstract", methods=method("run()V", "", "public abstract"))
    write_class(tmp_path, "LImpl;", interfaces=("LTask;",), methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main()V", """
invoke-static {}, LExternal;->create()Ljava/lang/Object;
move-result-object v0
check-cast v0, LTask;
invoke-interface {v0}, LTask;->run()V
return-void
""", "public static"))
    assert calls(extract(tmp_path)) == {("LCaller;->main()V", "LImpl;->run()V"): 1}


def test_interface_default_method_and_super_avoid_same_name_false_match(tmp_path):
    write_class(tmp_path, "LDefault;", flags="public interface abstract", methods=method())
    write_class(tmp_path, "LImpl;", interfaces=("LDefault;",), methods=method("call()V", """
invoke-super {p0}, LDefault;->run()V
return-void
"""))
    write_class(tmp_path, "LCaller;", methods=method("main()V", """
new-instance v0, LImpl;
invoke-interface {v0}, LDefault;->run()V
return-void
""", "public static"))
    assert calls(extract(tmp_path)) == {("LCaller;->main()V", "LDefault;->run()V"): 1,
                                       ("LImpl;->call()V", "LDefault;->run()V"): 1}


def test_mixed_parameter_local_range_uses_register_aliases(tmp_path):
    write_class(tmp_path, "LTask;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main(LTask;)V", """
new-instance v0, Landroid/os/Handler;
invoke-virtual/range {v0 .. p0}, Landroid/os/Handler;->post(Ljava/lang/Runnable;)Z
return-void
""", "public static", ".locals 1"))
    assert calls(extract(tmp_path)) == {("LCaller;->main(LTask;)V", "LTask;->run()V"): 1}


def test_duplicate_class_across_dex_fails(tmp_path):
    write_class(tmp_path, "LApp;", methods=method())
    write_class(tmp_path, "LApp;", methods=method("other()V"), dex="smali_classes2")
    with pytest.raises(ValueError, match="Duplicate class"):
        extract(tmp_path)


def test_invoke_super_to_sdk_view_preserves_dispatch_after_override(tmp_path):
    write_class(tmp_path, "LTask;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LCustomView;", parent="Landroid/view/View;", methods=method(
        "post(Ljava/lang/Runnable;)Z", """
invoke-super {p0, p1}, Landroid/view/View;->post(Ljava/lang/Runnable;)Z
move-result v0
return v0
"""))
    assert calls(extract(tmp_path)) == {
        ("LCustomView;->post(Ljava/lang/Runnable;)Z", "LTask;->run()V"): 1}


def test_executor_callable_submit_uses_call_not_run(tmp_path):
    write_class(tmp_path, "LTask;", interfaces=("Ljava/util/concurrent/Callable;",), methods=method(
        "call()Ljava/lang/Object;", "const/4 v0, 0x0\nreturn-object v0") + method())
    write_class(tmp_path, "LCaller;", methods=method("main(Ljava/util/concurrent/ExecutorService;)V", """
new-instance v0, LTask;
invoke-interface {p0, v0}, Ljava/util/concurrent/ExecutorService;->submit(Ljava/util/concurrent/Callable;)Ljava/util/concurrent/Future;
return-void
""", "public static"))
    assert calls(extract(tmp_path)) == {
        ("LCaller;->main(Ljava/util/concurrent/ExecutorService;)V", "LTask;->call()Ljava/lang/Object;"): 1}


def test_bad_invoke_argument_count_cannot_create_dispatch_edge(tmp_path):
    write_class(tmp_path, "LTask;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main(Landroid/os/Handler;)V", """
new-instance v0, LTask;
invoke-virtual {p0, v0, v1}, Landroid/os/Handler;->post(Ljava/lang/Runnable;)Z
return-void
""", "public static"))
    graph = extract(tmp_path)
    assert not calls(graph)
    assert graph["call_sites"][0]["unresolved_reasons"] == ["invoke-register-word-count-mismatch"]


@pytest.mark.parametrize("tokenized", [False, True])
def test_call_sites_and_aliases_survive_extraction_save_reload(tmp_path, tokenized):
    write_class(tmp_path, "LTask;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main(Landroid/os/Handler;LTask;)V", """
invoke-virtual {p0, p1}, Landroid/os/Handler;->post(Ljava/lang/Runnable;)Z
return-void
""", "public static"))
    obj = extract(tmp_path)
    before = graph_from_dict(obj)
    output = tmp_path / "graph.json"
    save_graph(before, output, tokenized=tokenized)
    after = load_graph(output)
    assert after.call_sites == obj["call_sites"]
    assert after.call_counts.tolist() == [1.0]
    assert [f.register_aliases for f in after.functions] == [f.register_aliases for f in before.functions]
    assert after.metadata["call_resolution_profile"] == "cha-local-types-framework-v1"


def test_array_load_reused_register_keeps_new_possible_receiver(tmp_path):
    write_class(tmp_path, "LBase;", methods=method())
    write_class(tmp_path, "LA;", parent="LBase;", methods=method())
    write_class(tmp_path, "LB;", parent="LBase;", methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main([LB;)V", """
new-instance v0, LA;
const/4 v1, 0x0
aget-object v0, p0, v1
invoke-virtual {v0}, LBase;->run()V
return-void
""", "public static"))
    assert calls(extract(tmp_path)) == {("LCaller;->main([LB;)V", "LA;->run()V"): 1,
                                       ("LCaller;->main([LB;)V", "LB;->run()V"): 1}


def test_framework_receiver_with_known_incompatible_type_does_not_get_fallback(tmp_path):
    write_class(tmp_path, "LTask;", interfaces=("Ljava/lang/Runnable;",), methods=method())
    write_class(tmp_path, "LUnrelated;")
    write_class(tmp_path, "LCaller;", methods=method("main()V", """
new-instance v0, LUnrelated;
new-instance v1, LTask;
invoke-virtual {v0, v1}, Landroid/os/Handler;->post(Ljava/lang/Runnable;)Z
return-void
""", "public static"))
    graph = extract(tmp_path)
    assert not calls(graph)
    assert graph["call_sites"][0]["unresolved_reasons"] == ["no-compatible-receiver-type"]


@pytest.mark.parametrize("assignment", ["move-exception v0", "invoke-custom {}, call_site_0(\"factory\", ()Ljava/lang/Object;)@LBootstrap;\nmove-result-object v0"])
def test_unknown_reference_assignment_cannot_leave_stale_exact_type_as_only_receiver(tmp_path, assignment):
    write_class(tmp_path, "LBase;", methods=method())
    write_class(tmp_path, "LA;", parent="LBase;", methods=method())
    write_class(tmp_path, "LB;", parent="LBase;", methods=method())
    write_class(tmp_path, "LCaller;", methods=method("main()V", f"""
new-instance v0, LA;
{assignment}
move-object v1, v0
invoke-virtual {{v1}}, LBase;->run()V
return-void
""", "public static"))
    graph = extract(tmp_path)
    assert ("LCaller;->main()V", "LB;->run()V") in calls(graph)
    assert graph["call_sites"][-1]["unresolved_reasons"] == ["unknown-receiver-type-uses-declared-hierarchy"]


@pytest.mark.parametrize("signature,body", [
    ("main([LB;)V", """
const/4 v0, 0x0
aget-object p0, p0, v0
invoke-virtual {p0}, LBase;->run()V
return-void
"""),
    ("main([[LB;)V", """
const/4 v2, 0x0
move-object v0, p0
aget-object v1, v0, v2
aget-object v0, v1, v2
invoke-virtual {v0}, LBase;->run()V
return-void
"""),
])
def test_self_and_cyclic_array_load_constraints_reach_fixed_point(tmp_path, signature, body):
    write_class(tmp_path, "LBase;", methods=method())
    write_class(tmp_path, "LB;", parent="LBase;", methods=method())
    write_class(tmp_path, "LCaller;", methods=method(signature, body, "public static"))
    assert calls(extract(tmp_path)) == {("LCaller;->" + signature, "LB;->run()V"): 1}
