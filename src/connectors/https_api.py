import http.client
import ipaddress
import re
import socket
import ssl
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from urllib.parse import (
    unquote,
    urlencode,
    urlsplit,
)

from src.connectors.base import (
    ConnectorExecutionError,
    ConnectorRequest,
    ConnectorResult,
)
from src.connectors.tool_adapter import (
    ConnectorToolConfig,
    build_connector_tool_registration,
)
from src.security.authorization import (
    Capability,
)
from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    ToolSecurityRegistration,
)

_MAX_TIMEOUT_SECONDS = 30.0
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_PATH_LENGTH = 4096
_MAX_REQUEST_TARGET_LENGTH = 8192
_MAX_QUERY_ITEMS = 50

_HEADER_NAME_PATTERN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")

_FORBIDDEN_SERVER_HEADERS = frozenset(
    {
        "connection",
        "content-length",
        "host",
        "proxy-authorization",
        "transfer-encoding",
    }
)


class HttpsApiConnectorConfigurationError(ValueError):
    pass


def _normalize_dns_host(
    value: str,
) -> str:
    if not isinstance(
        value,
        str,
    ):
        raise HttpsApiConnectorConfigurationError("HTTPS host must be a string.")

    host = value.strip().rstrip(".").lower()

    if not host:
        raise HttpsApiConnectorConfigurationError("HTTPS host must not be empty.")

    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise HttpsApiConnectorConfigurationError("HTTPS IP literals are not allowed.")

    try:
        normalized = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise HttpsApiConnectorConfigurationError("HTTPS host is invalid.") from exc

    if not normalized:
        raise HttpsApiConnectorConfigurationError("HTTPS host is invalid.")

    return normalized


def _contains_control_character(
    value: str,
) -> bool:
    return any(ord(character) < 32 or ord(character) == 127 for character in value)


def _validate_path_value(
    value: str,
) -> None:
    if len(value) > _MAX_PATH_LENGTH:
        raise ConnectorExecutionError("HTTPS request path is too long.")

    if _contains_control_character(value):
        raise ConnectorExecutionError("HTTPS request path is invalid.")

    parsed = urlsplit(value)

    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        raise ConnectorExecutionError("HTTPS request path must not contain URL authority.")

    decoded = unquote(value)

    if "\\" in decoded or _contains_control_character(decoded):
        raise ConnectorExecutionError("HTTPS request path is invalid.")

    if decoded.startswith("//"):
        raise ConnectorExecutionError("HTTPS request path must not contain URL authority.")

    segments = [segment for segment in decoded.split("/") if segment]

    if any(
        segment
        in {
            ".",
            "..",
        }
        for segment in segments
    ):
        raise ConnectorExecutionError("HTTPS request path traversal is not allowed.")


def _resolve_public_ip(
    host: str,
    port: int,
) -> str:
    try:
        results = socket.getaddrinfo(
            host,
            port,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
        )
    except socket.gaierror as exc:
        raise ConnectorExecutionError("HTTPS target resolution failed.") from exc

    addresses = sorted({str(result[4][0]) for result in results})

    if not addresses:
        raise ConnectorExecutionError("HTTPS target resolution failed.")

    for value in addresses:
        try:
            address = ipaddress.ip_address(value)
        except ValueError as exc:
            raise ConnectorExecutionError(
                "HTTPS target resolution returned an invalid address."
            ) from exc

        if not address.is_global:
            raise ConnectorExecutionError("HTTPS target resolved to a non-public address.")

    return addresses[0]


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        *,
        host: str,
        resolved_ip: str,
        timeout: float,
    ):
        super().__init__(
            host=host,
            port=443,
            timeout=timeout,
            context=(ssl.create_default_context()),
        )

        self._resolved_ip = resolved_ip

    def connect(self) -> None:
        raw_socket = socket.create_connection(
            (
                self._resolved_ip,
                self.port,
            ),
            self.timeout,
            self.source_address,
        )

        try:
            self.sock = self._context.wrap_socket(
                raw_socket,
                server_hostname=(self.host),
            )
        except OSError:
            raw_socket.close()
            raise


class HttpsApiConnector:
    def __init__(
        self,
        *,
        name: str,
        description: str,
        base_url: str,
        allowed_hosts: Iterable[str],
        server_headers: (Mapping[str, str] | None) = None,
        timeout_seconds: float = 5.0,
        max_response_bytes: int = (1024 * 1024),
    ):
        if not isinstance(name, str) or not name.strip():
            raise (HttpsApiConnectorConfigurationError("HTTPS connector name must not be empty."))

        if (
            not isinstance(
                description,
                str,
            )
            or not description.strip()
        ):
            raise (
                HttpsApiConnectorConfigurationError(
                    "HTTPS connector description must not be empty."
                )
            )

        if (
            not isinstance(
                base_url,
                str,
            )
            or not base_url.strip()
        ):
            raise (HttpsApiConnectorConfigurationError("HTTPS base URL must not be empty."))

        if isinstance(
            allowed_hosts,
            (
                str,
                bytes,
            ),
        ):
            raise (
                HttpsApiConnectorConfigurationError(
                    "HTTPS allowed hosts must be an iterable of host names."
                )
            )

        normalized_hosts = frozenset(_normalize_dns_host(host) for host in allowed_hosts)

        if not normalized_hosts:
            raise (HttpsApiConnectorConfigurationError("HTTPS allowed hosts must not be empty."))

        try:
            parsed = urlsplit(base_url.strip())

            port = parsed.port
        except ValueError as exc:
            raise (HttpsApiConnectorConfigurationError("HTTPS base URL is invalid.")) from exc

        if parsed.scheme.lower() != "https":
            raise (HttpsApiConnectorConfigurationError("HTTPS connector requires an https URL."))

        if parsed.username is not None or parsed.password is not None:
            raise (
                HttpsApiConnectorConfigurationError("HTTPS base URL must not contain credentials.")
            )

        if parsed.hostname is None:
            raise (HttpsApiConnectorConfigurationError("HTTPS base URL must contain a host."))

        host = _normalize_dns_host(parsed.hostname)

        if host not in normalized_hosts:
            raise (
                HttpsApiConnectorConfigurationError(
                    "HTTPS base host is not in the server allowlist."
                )
            )

        if port is not None and port != 443:
            raise (HttpsApiConnectorConfigurationError("HTTPS connector only allows port 443."))

        if parsed.query or parsed.fragment:
            raise (
                HttpsApiConnectorConfigurationError(
                    "HTTPS base URL must not contain query or fragment."
                )
            )

        try:
            _validate_path_value(parsed.path)
        except ConnectorExecutionError as exc:
            raise (HttpsApiConnectorConfigurationError("HTTPS base URL path is invalid.")) from exc

        if (
            isinstance(
                timeout_seconds,
                bool,
            )
            or not isinstance(
                timeout_seconds,
                (
                    int,
                    float,
                ),
            )
            or timeout_seconds <= 0
            or timeout_seconds > _MAX_TIMEOUT_SECONDS
        ):
            raise (
                HttpsApiConnectorConfigurationError(
                    "HTTPS timeout must be greater than zero and at most 30 seconds."
                )
            )

        if (
            isinstance(
                max_response_bytes,
                bool,
            )
            or not isinstance(
                max_response_bytes,
                int,
            )
            or max_response_bytes <= 0
            or max_response_bytes > _MAX_RESPONSE_BYTES
        ):
            raise (HttpsApiConnectorConfigurationError("HTTPS response limit is invalid."))

        headers: dict[
            str,
            str,
        ] = {}

        for key, value in (server_headers or {}).items():
            if not isinstance(key, str) or not _HEADER_NAME_PATTERN.fullmatch(key):
                raise (HttpsApiConnectorConfigurationError("HTTPS server header name is invalid."))

            if not isinstance(
                value,
                str,
            ):
                raise (
                    HttpsApiConnectorConfigurationError(
                        "HTTPS server header value must be a string."
                    )
                )

            if "\r" in value or "\n" in value or _contains_control_character(value):
                raise (HttpsApiConnectorConfigurationError("HTTPS server header value is invalid."))

            normalized_key = key.strip()

            if normalized_key.lower() in _FORBIDDEN_SERVER_HEADERS:
                raise (HttpsApiConnectorConfigurationError("HTTPS server header is not allowed."))

            headers[normalized_key] = value

        self._name = name.strip().lower()

        self._description = description.strip()

        self._host = host
        self._port = 443

        self._base_path = parsed.path.rstrip("/")

        self._allowed_hosts = normalized_hosts

        self._server_headers = MappingProxyType(headers)

        self._timeout_seconds = float(timeout_seconds)

        self._max_response_bytes = max_response_bytes

        self._started = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def host(self) -> str:
        return self._host

    @property
    def started(self) -> bool:
        return self._started

    @property
    def timeout_seconds(
        self,
    ) -> float:
        return self._timeout_seconds

    @property
    def max_response_bytes(
        self,
    ) -> int:
        return self._max_response_bytes

    def start(self) -> None:
        self._started = True

    def close(self) -> None:
        self._started = False

    @staticmethod
    def _query_string(
        value: object,
    ) -> str:
        if value is None:
            return ""

        if not isinstance(
            value,
            Mapping,
        ):
            raise ConnectorExecutionError("HTTPS query must be a mapping.")

        if len(value) > _MAX_QUERY_ITEMS:
            raise ConnectorExecutionError("HTTPS query contains too many items.")

        normalized: list[tuple[str, str]] = []

        for key, item in value.items():
            if (
                not isinstance(
                    key,
                    str,
                )
                or not key
            ):
                raise ConnectorExecutionError("HTTPS query keys must be non-empty strings.")

            if not isinstance(
                item,
                str,
            ):
                raise ConnectorExecutionError("HTTPS query values must be strings.")

            if _contains_control_character(key) or _contains_control_character(item):
                raise ConnectorExecutionError("HTTPS query is invalid.")

            normalized.append(
                (
                    key,
                    item,
                )
            )

        return urlencode(normalized)

    def _request_target(
        self,
        arguments: Mapping[
            str,
            object,
        ],
    ) -> str:
        allowed_keys = {
            "path",
            "query",
        }

        if set(arguments) - allowed_keys:
            raise ConnectorExecutionError("HTTPS request contains unsupported arguments.")

        path_value = arguments.get(
            "path",
            "",
        )

        if not isinstance(
            path_value,
            str,
        ):
            raise ConnectorExecutionError("HTTPS request path must be a string.")

        _validate_path_value(path_value)

        relative = path_value.lstrip("/")

        if self._base_path:
            target = self._base_path

            if relative:
                target += "/" + relative
        else:
            target = "/" + relative

        if not target:
            target = "/"

        query = self._query_string(arguments.get("query"))

        if query:
            target += "?" + query

        if len(target) > _MAX_REQUEST_TARGET_LENGTH:
            raise ConnectorExecutionError("HTTPS request target is too long.")

        return target

    def _read_response(
        self,
        response: (http.client.HTTPResponse),
    ) -> ConnectorResult:
        status = response.status

        if 300 <= status < 400:
            raise ConnectorExecutionError("HTTPS redirects are not allowed.")

        if status < 200 or status >= 300:
            raise ConnectorExecutionError("HTTPS upstream returned a non-success status.")

        content_length = response.getheader("Content-Length")

        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError as exc:
                raise ConnectorExecutionError("HTTPS response has invalid content length.") from exc

            if declared_length < 0 or declared_length > self._max_response_bytes:
                raise ConnectorExecutionError("HTTPS response exceeds the configured size limit.")

        payload = response.read(self._max_response_bytes + 1)

        if len(payload) > self._max_response_bytes:
            raise ConnectorExecutionError("HTTPS response exceeds the configured size limit.")

        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConnectorExecutionError("HTTPS response must be valid UTF-8.") from exc

        return ConnectorResult(
            output={
                "status": status,
                "content_type": (response.getheader("Content-Type") or ""),
                "text": text,
            }
        )

    def invoke(
        self,
        request: ConnectorRequest,
    ) -> ConnectorResult:
        if not self._started:
            raise ConnectorExecutionError("HTTPS connector is not started.")

        target = self._request_target(request.arguments)

        resolved_ip = _resolve_public_ip(
            self._host,
            self._port,
        )

        connection = _PinnedHTTPSConnection(
            host=self._host,
            resolved_ip=(resolved_ip),
            timeout=(self._timeout_seconds),
        )

        try:
            connection.request(
                "GET",
                target,
                headers=dict(self._server_headers),
            )

            response = connection.getresponse()

            return self._read_response(response)

        except (
            OSError,
            http.client.HTTPException,
        ) as exc:
            raise ConnectorExecutionError("HTTPS request failed.") from exc

        finally:
            connection.close()


def build_https_api_tool_registration(
    connector: HttpsApiConnector,
) -> ToolSecurityRegistration:
    return build_connector_tool_registration(
        connector,
        ConnectorToolConfig(
            name=connector.name,
            description=(connector.description),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                    },
                    "query": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "string",
                        },
                    },
                },
                "additionalProperties": (False),
            },
            category=(ToolCategory.EXTERNAL_IO),
            risk_level=(ToolRiskLevel.HIGH),
            required_capability=(Capability.TOOL_EXTERNAL_IO),
            decision=(ToolPolicyDecision.APPROVAL_REQUIRED),
        ),
    )
