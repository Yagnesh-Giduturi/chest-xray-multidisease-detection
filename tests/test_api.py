from types import SimpleNamespace
from starlette.datastructures import UploadFile
from fastapi import HTTPException
from app.api.routes import health, model_info, evaluation, predict, training_status
from app.inference.predictor import Predictor


def test_health_and_model_routes_without_checkpoint(tmp_path):
    predictor=Predictor(tmp_path/"absent.pt", "cpu")
    request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(predictor=predictor)))
    assert health(request)=={"status":"ok","model_available":False}
    assert model_info(request)["available"] is False
    request.app.state.training_status={"state":"idle","epoch":0,"logs":[]}
    assert training_status(request)["state"]=="idle"
    request.app.state.evaluation_path=tmp_path/"not-found.json"
    assert evaluation(request)["available"] is False


def test_predict_route_refuses_to_invent_result_without_checkpoint(tmp_path):
    predictor=Predictor(tmp_path/"absent.pt", "cpu")
    request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(predictor=predictor)))
    upload=UploadFile(filename="bad.png", file=None)
    coroutine=predict(request, upload)
    try:
        coroutine.send(None)
    except HTTPException as exc:
        assert exc.status_code==503
    else:
        raise AssertionError("Prediction must be unavailable without trained weights")
