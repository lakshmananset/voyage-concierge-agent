"""Synthetic Travel Catalog MCP Server (stdio transport).

Exposes currency conversion, destination catalog discovery, and synthetic entry
advisory lookups via the Model Context Protocol (MCP) so ADK agents (or any
MCP-compatible client) can discover and call tools over a standard boundary.
"""

from __future__ import annotations

from typing import Any

try:
    from mcp.server.mcpserver import MCPServer  # mcp >= 2.0
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[attr-defined,no-redef]

from voyage_concierge.data.synthetic_catalog import (
    CATALOG_VERSION,
    FX_RATES_FROM_USD,
    SYNTHETIC_HOTELS,
    SYNTHETIC_VISA_ADVISORIES,
)

mcp = MCPServer("voyage-travel-catalog")


@mcp.tool()
def convert_currency(amount_usd: float, target_currency: str) -> dict[str, Any]:
    """Convert a USD amount into a supported travel currency using synthetic rates."""
    code = target_currency.strip().upper()
    if code not in FX_RATES_FROM_USD:
        return {
            "status": "error",
            "error_code": "UNSUPPORTED_CURRENCY",
            "supported_currencies": sorted(FX_RATES_FROM_USD.keys()),
        }
    rate = FX_RATES_FROM_USD[code]
    return {
        "status": "ok",
        "catalog_version": CATALOG_VERSION,
        "amount_usd": round(amount_usd, 2),
        "target_currency": code,
        "exchange_rate": rate,
        "converted_amount": round(amount_usd * rate, 2),
    }


@mcp.tool()
def list_supported_destinations() -> dict[str, Any]:
    """List all synthetic cities supported by the Voyage Concierge catalog."""
    cities = sorted({h["city"] for h in SYNTHETIC_HOTELS})
    return {
        "status": "ok",
        "catalog_version": CATALOG_VERSION,
        "destinations": cities,
    }


@mcp.tool()
def check_entry_advisory(city: str) -> dict[str, Any]:
    """Return synthetic entry and transit advisory notes for a destination city."""
    note = SYNTHETIC_VISA_ADVISORIES.get(city.strip().lower())
    if not note:
        return {
            "status": "error",
            "error_code": "CITY_NOT_FOUND",
            "message": f"No entry advisory found for '{city}'.",
        }
    return {
        "status": "ok",
        "city": city.strip().title(),
        "advisory": note,
    }


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
