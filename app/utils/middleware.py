"""Reject oversized upload bodies before multipart parsing can spool them to disk."""
from starlette.responses import JSONResponse
from starlette.formparsers import MultiPartException


class RequestBodyTooLarge(Exception):
    pass


class MultipartBodyTooLarge(MultiPartException):
    """MultipartParser catches this type and closes any spooled files before unwinding."""


class UploadSizeLimitMiddleware:
    def __init__(self, app, max_upload_bytes: int, multipart_overhead: int = 256 * 1024,
                 training_json_limit: int = 64 * 1024):
        self.app = app
        self.limits = {
            "/predict": max_upload_bytes + multipart_overhead,
            "/explain": max_upload_bytes + multipart_overhead,
            "/training/start": training_json_limit,
        }

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") not in self.limits:
            await self.app(scope, receive, send)
            return
        limit = self.limits[scope["path"]]
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        try:
            content_length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            content_length = 0
        if content_length > limit:
            await JSONResponse({"detail": "Request body exceeds the configured size limit."}, status_code=413)(scope, receive, send)
            return
        received = 0
        exceeded = False

        async def limited_receive():
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    if scope["path"] in {"/predict", "/explain"}:
                        raise MultipartBodyTooLarge("Request body exceeds the configured size limit.")
                    raise RequestBodyTooLarge
            return message

        async def limited_send(message):
            # Replace any parser-generated 400 with our consistent 413 response.
            if not exceeded:
                await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except RequestBodyTooLarge:
            exceeded = True
        if exceeded:
            await JSONResponse({"detail": "Request body exceeds the configured size limit."}, status_code=413)(scope, receive, send)
