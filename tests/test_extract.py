import json

import pytest

from sadg.extract import extract_smali, load_sensitive_apis, parse_smali_file


SMALI = r"""
.class public Ltest/App;
.super Ljava/lang/Object;
.method public static main()V
    .locals 2
    const/4 v0, 0x0
    :try_start
    invoke-static {}, Ltest/App;->helper()V
    invoke-static {}, Ltest/App;->helper()V
    invoke-static {}, Landroid/Test;->sensitive()V
    packed-switch v0, :switch_data
    :try_end
    goto :done
    :case_a
    const/4 v1, 0x1
    goto :done
    :handler
    move-exception v0
    :done
    return-void
    .catch Ljava/lang/Exception; {:try_start .. :try_end} :handler
    :switch_data
    .packed-switch 0x0
        :case_a
    .end packed-switch
.end method
.method public static helper()V
    .locals 0
    return-void
.end method
.method public abstract noBody()V
.end method
"""


def test_extract_direct_counts_switch_exception_and_external_api(tmp_path):
    path = tmp_path / "App.smali"
    path.write_text(SMALI)
    graph = extract_smali(tmp_path, "unit", 1, {"Landroid/Test;->sensitive()V"})
    assert len(graph["functions"]) == 2
    assert graph["calls"] == [{"source": "Ltest/App;->main()V", "target": "Ltest/App;->helper()V", "count": 2}]
    main = next(item for item in graph["functions"] if "main" in item["function_id"])
    assert main["sensitive"] is True
    assert sum(len(block) for block in main["blocks"]) == 10
    # The switch has both a case and fall-through; protected blocks gain
    # a handler edge, while no payload directives become model instructions.
    index = next(i for i, block in enumerate(main["blocks"]) if block[-1].startswith("packed-switch"))
    assert len([edge for edge in main["edges"] if edge[0] == index]) == 3
    assert graph["metadata"]["call_resolution"] == "cha-local-types-framework-v1"
    sites = [site for site in graph["call_sites"] if site["source"] == main["function_id"]]
    assert [site["instruction_index"] for site in sites] == [1, 2, 3]
    assert sites[-1]["external_targets"] == ["Landroid/Test;->sensitive()V"]


def test_taxonomy_must_be_explicit_full_signatures(tmp_path):
    path = tmp_path / "api.txt"
    path.write_text("# frozen\nLandroid/Test;->sensitive()V\n")
    assert load_sensitive_apis(path) == {"Landroid/Test;->sensitive()V"}
    path.write_text("android.Test.sensitive\n")
    with pytest.raises(ValueError, match="Dalvik"):
        load_sensitive_apis(path)


def test_unresolved_branch_fails_instead_of_silent_incorrect_cfg(tmp_path):
    path = tmp_path / "broken.smali"
    path.write_text(".class public LA;\n.method public x()V\ngoto :missing\nreturn-void\n.end method\n")
    with pytest.raises(ValueError, match="unresolved"):
        parse_smali_file(path)


@pytest.mark.parametrize("diagnostic", ["#unknown opcode: 0xf3", "#Invalid reference",
                                      "#disallowed odex opcode", "#invalid payload reference"])
def test_decoder_nop_substitutions_are_not_misreported_as_recovered_code(tmp_path, diagnostic):
    path = tmp_path / "unrecoverable.smali"
    path.write_text(".class public LA;\n.method public x()V\n" + diagnostic + "\nnop\nreturn-void\n.end method\n")
    with pytest.raises(ValueError, match="decoder reported unrecoverable bytecode"):
        parse_smali_file(path)
