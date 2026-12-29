from http.client import HTTPException

import httplib2


class SingleAttemptHttp(httplib2.Http):
    def __init__(self, timeout: int = 30) -> None:
        super().__init__(timeout=timeout)
        self.follow_redirects = False

    def _conn_request(self, conn, request_uri, method, body, headers):
        try:
            if conn.sock is None:
                conn.connect()
            conn.request(method, request_uri, body, headers)
            response = conn.getresponse()
            content = b"" if method == "HEAD" else response.read()
            response = httplib2.Response(response)
            if method == "HEAD":
                conn.close()
            else:
                content = httplib2._decompressContent(
                    response, content, self.limit_kwargs
                )
            return response, content
        except (OSError, HTTPException, httplib2.HttpLib2Error, KeyboardInterrupt):
            conn.close()
            raise
