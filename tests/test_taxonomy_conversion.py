import hashlib
import json

import pytest

from tools.convert_flowdroid_taxonomy import convert_text, main, parse_line, type_descriptor


def test_arrays_constructors_permissions_and_inner_classes():
    result = parse_line(
        "<android.example.C$Inner: void <init>(int, java.lang.String[][], byte[])> "
        "android.permission.INTERNET android.permission.READ_PHONE_STATE -> _BOTH_"
    )
    assert result == (
        "Landroid/example/C$Inner;-><init>(I[[Ljava/lang/String;[B)V", "_BOTH_",
        ["android.permission.INTERNET", "android.permission.READ_PHONE_STATE"],
    )
    assert parse_line("<a.B: void <clinit>()> -> _SINK_")[0] == "La/B;-><clinit>()V"


@pytest.mark.parametrize("java,dalvik", [
    ("boolean", "Z"), ("byte", "B"), ("short", "S"), ("char", "C"),
    ("int", "I"), ("long", "J"), ("float", "F"), ("double", "D"),
    ("java.lang.String[][]", "[[Ljava/lang/String;"), ("int[][]", "[[I"),
])
def test_descriptors(java, dalvik):
    assert type_descriptor(java) == dalvik


def test_comments_duplicates_and_line_provenance():
    signatures, report = convert_text(
        "% <a.B: void bad)> -> _SINK_\n\n# comment\n// comment\n"
        "<a.B: int[] get()> -> _SOURCE_\n<a.B: int[] get()> -> _SINK_\n"
    )
    assert signatures == ["La/B;->get()[I"]
    assert report["active_definition_count"] == 2
    assert report["duplicate_signature_count"] == 1
    assert report["blank_or_comment_line_count"] == 4
    assert report["definitions"][0]["line"] == 5


@pytest.mark.parametrize("bad", [
    "<a.B: java.lang.String getLoginPage)> -> _SOURCE_",
    "<a.B: void good()> -> _UNKNOWN_",
    "<a.B: void good()> -> _SINK_ trailing-content",
    "<a.B: void good()> random-text -> _SINK_",
    "<a.B: int <init>()> -> _SOURCE_",
    "<a.B: void <clinit>(int)> -> _SOURCE_",
    "<a.B: void good(void)> -> _SOURCE_",
    "<a.B: void[] good()> -> _SOURCE_",
    "<a.B: void good(int,)> -> _SOURCE_",
    "<a.B: void good(java.util.List<java.lang.String>)> -> _SOURCE_",
    "<a.B: void good(int count)> -> _SOURCE_",
    "unexpected line",
])
def test_unknown_active_syntax_fails_with_location(bad):
    with pytest.raises(ValueError, match="line 2"):
        convert_text("% ignored\n" + bad)


def test_cli_hashes_and_does_not_emit_partial_invalid_taxonomy(tmp_path):
    source, output = tmp_path / "source.txt", tmp_path / "api.txt"
    source.write_text("<a.B: boolean get()> -> _SOURCE_\n", encoding="utf-8")
    args = [str(source), str(output), "--commit", "1" * 40,
            "--source-url", "https://example.org/" + "1" * 40 + "/source.txt"]
    main(args)
    assert output.read_bytes() == b"La/B;->get()Z\n"
    report = json.loads(output.with_suffix(".provenance.json").read_text())
    assert report["output_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert report["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    source.write_text("<a.B: boolean get()> -> _SOURCE_\nBAD\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        main(args)
    assert output.read_bytes() == b"La/B;->get()Z\n"
