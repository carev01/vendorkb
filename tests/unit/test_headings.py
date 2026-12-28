"""headings.nearest: the merged section's own heading over a quote."""
import pytest

from vendorkb.headings import nearest

TEXT = ("Protecting VMs\nVMware\n\nVMware tools are required.\n\n"
        "Hyper-V\nIntegration services are required.\n\n* Generation 2 only.\n\n"
        "The following table shows which tasks run on a\n cluster that has three nodes.\n\n"
        "[Azure Stack](https://x)\nNot linked headings.\n\nNote\nRestart the host.")


@pytest.mark.parametrize("quote, heading", [
    ("VMware tools are required.", None),  # under the chunk's own heading
    ("Integration services are required.", "Hyper-V"),
    ("Generation 2 only.", "Hyper-V"),  # over a list below the first paragraph
    ("cluster that has three nodes.", "Hyper-V"),  # a wrapped sentence is no heading
    ("Restart the host.", "Hyper-V"),  # neither is a note's label or a link
    ("not in the text", None)])
def test_the_nearest_heading_above_the_quote(quote, heading):
    assert nearest(TEXT, quote, ["Protecting VMs", "VMware"]) == heading


def test_a_heading_the_path_already_holds_is_not_repeated():
    assert nearest(TEXT, "Generation 2 only.", ["Protecting VMs", "**Hyper\\-V**"]) is None
