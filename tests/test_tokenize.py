"""Instruction operands retain semantic categories without identifier leakage."""
import pytest

from sadg.tokenize import instruction_features, tokenize_blocks


def test_range_registers_include_every_slot_in_first_use_order():
    registers = {}
    features = instruction_features("invoke-static/range {v4 .. v7}, Lapp/Work;->run(IIII)V", registers)
    assert registers == {"v4": 0, "v5": 1, "v6": 2, "v7": 3}
    assert [item for item in features if item.startswith("register:")] == [
        "register:0", "register:1", "register:2", "register:3"]
    assert instruction_features("move v8, v6", registers)[1:] == ["register:4", "register:2"]


def test_range_renaming_is_invariant_across_functions_and_blocks():
    first = [["invoke-static/range {v4 .. v7}, Lapp/Work;->run(IIII)V"], ["move v8, v6"]]
    second = [["invoke-static/range {p0 .. p3}, Lrenamed/Thing;->other(IIII)V"], ["move v10, p2"]]
    assert tokenize_blocks(first) == tokenize_blocks(second)


@pytest.mark.parametrize("bounds", ["v4 .. v2", "v0 .. v255", "v65535 .. v65536"])
def test_invalid_ranges_fail_instead_of_changing_operand_meaning(bounds):
    with pytest.raises(ValueError, match="Invalid Smali register range"):
        instruction_features(f"invoke-static/range {{{bounds}}}, Lapp/Work;->run()V")


def test_mixed_alias_range_requires_method_layout():
    with pytest.raises(ValueError, match="register-layout"):
        instruction_features("invoke-static/range {v4 .. p2}, Lapp/Work;->run()V")


def test_method_layout_resolves_mixed_ranges_and_physical_aliases():
    aliases = {"p0": "v5", "p1": "v6", "p2": "v7"}
    first = [["invoke-static/range {v4 .. p2}, Lapp/Work;->run(IIII)V"], ["move p0, v5"]]
    second = [["invoke-static/range {v4 .. v7}, Lapp/Work;->run(IIII)V"], ["move v5, v5"]]
    assert tokenize_blocks(first, register_aliases=aliases) == tokenize_blocks(second)
    registers = {}
    features = instruction_features("move p1, v6", registers, aliases)
    assert features == ["opcode:move", "register:0", "register:0"]
    assert registers == {"v6": 0}


def test_aliases_do_not_rewrite_text_inside_other_operand_categories():
    aliases = {"p0": "v5", "p1": "v6"}
    assert instruction_features('const-string p0, "p1 :p1 Lapp/p1;"', register_aliases=aliases) == instruction_features(
        'const-string v5, "p1 :p1 Lapp/p1;"')
    assert instruction_features("if-eqz p0, :p1", register_aliases=aliases) == instruction_features(
        "if-eqz v5, :p1")
    assert instruction_features("sget p0, Lapp/p1;->p1:I", register_aliases=aliases) == instruction_features(
        "sget v5, Lapp/p1;->p1:I")


@pytest.mark.parametrize("descriptor", ["Z", "B", "S", "C", "I", "J", "F", "D"])
def test_standalone_primitive_type_operands_are_retained(descriptor):
    features = instruction_features(f"const-class v0, {descriptor}")
    assert "type:" + descriptor in features
    assert not any(item.startswith("integer:") for item in features)


def test_application_reference_names_removed_but_signature_types_retained():
    first = instruction_features("invoke-static {v0}, Lapp/Original;->secret(IJ[[Lapp/Arg;[B)Lapp/Result;")
    second = instruction_features("invoke-static {v5}, Lnew/Renamed;->changed(IJ[[Lnew/Value;[B)Lnew/Output;")
    assert first == second
    assert {"reference:method", "type:I", "type:J", "array-rank:2", "array-rank:1", "type:B"} <= set(first)
    assert "type:V" not in first
    assert not any("Original" in item or "secret" in item for item in first)
    assert instruction_features("iget v0, v1, Lapp/Original;->secret:I") == instruction_features(
        "iget p1, v8, Lnew/Renamed;->changed:I")


def test_platform_family_and_array_reference_type_are_retained():
    features = instruction_features("invoke-virtual {v0}, [Ljava/lang/Object;->clone()Ljava/lang/Object;")
    assert {"array-rank:1", "type:platform", "api-family:Ljava/lang/", "reference:method"} <= set(features)
    first = instruction_features("new-array v0, v1, [[Lapp/Original;")
    second = instruction_features("new-array v4, v2, [[Lnew/Renamed;")
    assert first == second
    assert "array-rank:2" in first


@pytest.mark.parametrize("label", [":v100", ":123", ":Lapp/Name;", ":cond_7"])
def test_label_names_are_not_registers_numbers_or_object_types(label):
    registers = {}
    features = instruction_features(f"if-eqz v0, {label}", registers)
    assert features == ["opcode:if-eqz", "register:0", "operand:branch-target"]
    assert registers == {"v0": 0}


def test_strings_do_not_create_other_operand_categories():
    features = instruction_features('const-string v0, "v12 :v9 123 Lapp/Foo; # keep" # ignore')
    assert "operand:string" in features
    assert "str2:# " in features
    assert [item for item in features if item.startswith("register:")] == ["register:0"]
    assert not any(item.startswith(("integer:", "type:", "reference:")) for item in features)
    assert "operand:branch-target" not in features


def test_integer_buckets_and_instruction_boundaries():
    assert "integer:negative:log2:4" in instruction_features("const v0, -0x8")
    assert "integer:nonnegative:log2:4" in instruction_features("const v0, 15")
    assert "integer:nonnegative:log2:0" in instruction_features("const v0, 0")
    first = tokenize_blocks([["const/4 v0, 1", "move v1, v0"], ["return v1"]], 256)
    assert [len(block) for block in first] == [2, 1]
    assert first[0][0] != first[0][1]
    assert all(0 < value < 256 for block in first for instruction in block for value in instruction)
