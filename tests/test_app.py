from streamlit.testing.v1 import AppTest

from generate_dataset import ROOT


def test_input_to_result_and_reset():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run()
    assert not app.exception
    app.button[0].click().run()
    assert "Enter a request" in app.warning[0].value
    app.text_area(key="request_text").set_value("The third-floor hostel washroom tap has been leaking all night.").run()
    app.button[0].click().run()
    assert not app.exception
    assert any(value.value == "### Hostel" for value in app.markdown)
    app.text_area(key="request_text").set_value("zgratch xvorik plicktre lompex").run()
    assert not any(value.value == "### Hostel" for value in app.markdown)
    app.button[0].click().run()
    assert any(value.value == "### Manual Review" for value in app.markdown)
    app.button[1].click().run()
    assert not app.text_area(key="request_text").value
    assert not any(value.value == "### Manual Review" for value in app.markdown)


def test_sample_can_be_selected_and_classified():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run()
    app.selectbox(key="sample_picker").select("Unfamiliar words").run()
    assert app.text_area(key="request_text").value
    app.button[0].click().run()
    assert not app.exception
    assert any(value.value == "### Manual Review" for value in app.markdown)
    app.button[1].click().run()
    assert app.selectbox(key="sample_picker").value is None
