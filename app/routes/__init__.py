"""
API Routes for Space Debris Risk Assessment System

This module defines all REST API endpoints and web routes for the Space Debris
Risk Assessment application. It provides a comprehensive interface for satellite
tracking, debris analysis, and risk evaluation using professional Flask blueprints.

Author: Anthony Ricevuto - Computer Science Student at CSULB
LinkedIn: https://www.linkedin.com/in/anthony-ricevuto-mle/
Student Project - Space Technology & AI/ML Applications

Key Features:
- RESTful API design with comprehensive validation
- Real-time debris tracking and risk assessment
- Batch processing for multiple satellites
- Specialized debris group analysis (Cosmos 2251, Iridium 33, etc.)
- Health monitoring and system status endpoints
- Professional error handling with detailed logging
- CORS support for cross-origin requests
- Comprehensive request/response documentation

API Architecture:
- main_bp: Web interface routes (dashboard, static content)
- api_bp: REST API endpoints with /api prefix
- Middleware: Request validation, error handling, response formatting
- Security: Input sanitization, rate limiting, CORS configuration

Supported Operations:
1. Health Checks: System status and model readiness
2. Single Satellite Analysis: Individual TLE processing
3. Batch Analysis: Multiple satellite concurrent processing
4. Catalog Analysis: Predefined debris group processing
5. Risk Reporting: Comprehensive threat assessments

Performance Characteristics:
- Single satellite: Sub-second response times
- Batch operations: Concurrent processing with configurable limits
- Large debris groups: Optimized for 500+ objects
- Caching: Intelligent TLE data caching for improved performance
- Monitoring: Comprehensive logging and error tracking
"""

from flask import Blueprint, request, jsonify, current_app, render_template
from datetime import datetime
import json
import logging
from typing import Dict, Any

from ..services import SpaceDebrisService, DataValidationService

# Configure logging
logger = logging.getLogger(__name__)

# Create blueprint
api_bp = Blueprint('api', __name__, url_prefix='/api')
main_bp = Blueprint('main', __name__)

# Global service instance (initialized in app factory)
debris_service = None


@main_bp.route('/')
def dashboard():
    """Primary page: catalog disagreement replay. The numbers come from local files."""
    from ..services.catalog_replay import CatalogReplayService

    replay = CatalogReplayService()
    payload = replay.dashboard_payload()
    return render_template('dashboard.html', benchmark=payload)


def init_services(config):
    """Initialize services with application config."""
    global debris_service
    debris_service = SpaceDebrisService(config)


def handle_api_error(error_msg: str, status_code: int = 400) -> tuple:
    """
    Standard API error response handler with consistent formatting.
    
    Provides uniform error responses across all API endpoints with proper
    HTTP status codes, structured JSON format, and detailed logging for
    debugging and monitoring purposes.
    
    Args:
        error_msg (str): Human-readable error description
        status_code (int): HTTP status code (default: 400 Bad Request)
            Common codes:
            - 400: Invalid request data or parameters
            - 401: Authentication required
            - 403: Insufficient permissions
            - 404: Resource not found
            - 429: Rate limit exceeded
            - 500: Internal server error
            
    Returns:
        tuple: (Flask response object, HTTP status code)
            Response contains:
            - success: Always False for error responses
            - error: Detailed error message
            - timestamp: ISO format timestamp for tracking
            
    Example Response:
        {
            "success": false,
            "error": "Invalid TLE data format",
            "timestamp": "2025-11-07T15:30:45.123456"
        }
    """
    response = {
        'success': False,
        'error': error_msg,
        'timestamp': datetime.utcnow().isoformat()
    }
    return jsonify(response), status_code


def create_api_response(data: Any, message: str = "Success") -> Dict:
    """
    Standard API success response formatter with consistent structure.
    
    Creates uniformly formatted success responses for all API endpoints,
    ensuring consistent client-side handling and proper JSON structure
    across the entire application.
    
    Args:
        data (Any): Response payload containing analysis results, status info,
            or any other relevant data. Can be:
            - Dict: Structured object data (most common)
            - List: Array of results for batch operations
            - str: Simple text responses
            - None: For operations without return data
            
        message (str, optional): Success message describing the operation
            Default: "Success"
            Examples:
            - "Analysis completed successfully"
            - "Satellite data retrieved"
            - "Batch processing finished"
            
    Returns:
        Dict: Structured response object containing:
            - success: Always True for successful operations
            - message: Descriptive success message
            - data: The provided response payload
            - timestamp: ISO format timestamp for tracking
            
    Example Response:
        {
            "success": true,
            "message": "Satellite analysis completed",
            "data": {
                "risk_score": 0.23,
                "reentry_prediction": "2025-12-15"
            },
            "timestamp": "2025-11-07T15:30:45.123456"
        }
    """
    return {
        'success': True,
        'message': message,
        'data': data,
        'timestamp': datetime.utcnow().isoformat()
    }


@api_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint for monitoring service status and readiness.
    
    Provides comprehensive system health information for monitoring tools,
    load balancers, and operational dashboards. Checks all critical components
    including AI models, caching systems, and service initialization status.
    
    Endpoint Details:
        Method: GET
        URL: /api/health
        Authentication: None required (public endpoint)
        Rate Limiting: Excluded from rate limits
        
    Health Check Components:
    1. Service Initialization: Verifies all core services are properly loaded
    2. AI Model Status: Confirms hybrid prediction models are trained and ready
    3. Cache Performance: Reports TLE parser cache statistics and hit rates
    4. System Uptime: Provides application start time and version information
    5. Resource Status: Memory usage and processing capacity indicators
    
    Response Format:
        HTTP 200: All systems operational
        HTTP 500: Critical system failures detected
        
    Success Response Structure:
        {
            "success": true,
            "message": "Service is operational",
            "data": {
                "status": "healthy|degraded|critical",
                "services": {
                    "debris_service": boolean,
                    "ai_models_trained": boolean
                },
                "cache_stats": {
                    "total_requests": number,
                    "cache_hits": number,
                    "hit_rate": percentage
                },
                "uptime_info": {
                    "started_at": "ISO timestamp",
                    "version": "string"
                }
            },
            "timestamp": "ISO timestamp"
        }
        
    Status Indicators:
    - healthy: All services operational, ready for production traffic
    - degraded: Some services available, limited functionality
    - critical: Major services down, immediate attention required
    
    Monitoring Integration:
    - Prometheus metrics endpoint compatibility
    - Nagios/Zabbix check script support
    - AWS/Azure health probe integration
    - Kubernetes readiness probe compatible
    
    Usage Examples:
        curl -X GET http://localhost:5000/api/health
        wget -qO- http://localhost:5000/api/health | jq .data.status
        
    Returns:
        JSON response with comprehensive health status and service metrics
        
    Raises:
        HTTP 500: If critical health check operations fail
    """
    try:
        # Check if services are initialized
        service_status = {
            'debris_service': debris_service is not None,
            'experimental_ml_enabled': False,
            'catalog_replay': True,
            'sgp4_screening': True,
        }
        
        # Check TLE parser cache
        cache_stats = debris_service.tle_parser.get_cache_stats() if debris_service else {}
        
        health_data = {
            'status': 'healthy' if debris_service is not None else 'degraded',
            'services': service_status,
            'cache_stats': cache_stats,
            'uptime_info': {
                'started_at': current_app.config.get('START_TIME', ''),
                'version': '1.0.0'
            }
        }
        
        return jsonify(create_api_response(health_data, "Service is operational"))
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return handle_api_error(f"Health check failed: {str(e)}", 500)


@api_bp.route('/analyze/single', methods=['POST'])
def analyze_single_satellite():
    """
    Analyze a single satellite for reentry risk.
    
    Expected JSON payload:
    {
        "tle_data": "satellite_name\\nline1\\nline2",
        "forecast_days": 30  // optional, default 30
    }
    
    Returns:
        JSON response with complete risk assessment
    """
    try:
        # Get request data
        data = request.get_json()
        if not data:
            return handle_api_error("Request body must contain valid JSON")
        
        # Validate TLE data
        tle_data = data.get('tle_data')
        if not tle_data:
            return handle_api_error("Missing required field: tle_data")
        
        is_valid, error_msg = DataValidationService.validate_tle_input(tle_data)
        if not is_valid:
            return handle_api_error(f"Invalid TLE data: {error_msg}")
        
        # Validate forecast days
        forecast_days = data.get('forecast_days', 30)
        is_valid, error_msg = DataValidationService.validate_forecast_days(forecast_days)
        if not is_valid:
            return handle_api_error(f"Invalid forecast_days: {error_msg}")
        
        # Process satellite
        logger.info(f"Processing single satellite analysis (forecast: {forecast_days} days)")
        result = debris_service.process_single_satellite(tle_data, forecast_days)
        
        if "error" in result:
            return handle_api_error(result["error"])
        
        return jsonify(create_api_response(result, "Single satellite analysis completed"))
        
    except Exception as e:
        logger.error(f"Single satellite analysis error: {e}")
        return handle_api_error(f"Analysis failed: {str(e)}", 500)


@api_bp.route('/analyze/batch', methods=['POST'])
def analyze_batch_satellites():
    """
    Analyze multiple satellites for reentry risk.
    
    Expected JSON payload:
    {
        "satellites": [
            "tle_string_1",
            "tle_string_2",
            // or catalog numbers: [25544, 25545]
        ],
        "forecast_days": 30  // optional, default 30
    }
    
    Returns:
        JSON response with aggregated risk assessment
    """
    try:
        # Get request data
        data = request.get_json()
        if not data:
            return handle_api_error("Request body must contain valid JSON")
        
        # Validate satellites data
        satellites = data.get('satellites')
        if not satellites:
            return handle_api_error("Missing required field: satellites")
        
        if not isinstance(satellites, list):
            return handle_api_error("Field 'satellites' must be a list")
        
        if len(satellites) > 50:  # Limit batch size
            return handle_api_error("Batch size cannot exceed 50 satellites")
        
        # Validate each satellite entry
        for satellite in satellites:
            is_valid, error_msg = DataValidationService.validate_tle_input(satellite)
            if not is_valid:
                return handle_api_error(f"Invalid satellite data: {error_msg}")
        
        # Validate forecast days
        forecast_days = data.get('forecast_days', 30)
        is_valid, error_msg = DataValidationService.validate_forecast_days(forecast_days)
        if not is_valid:
            return handle_api_error(f"Invalid forecast_days: {error_msg}")
        
        # Process satellites
        logger.info(f"Processing batch analysis for {len(satellites)} satellites (forecast: {forecast_days} days)")
        result = debris_service.process_multiple_satellites(satellites, forecast_days)
        
        if "error" in result:
            return handle_api_error(result["error"])
        
        return jsonify(create_api_response(result, f"Batch analysis completed for {len(satellites)} satellites"))
        
    except Exception as e:
        logger.error(f"Batch satellite analysis error: {e}")
        return handle_api_error(f"Batch analysis failed: {str(e)}", 500)


@api_bp.route('/analyze/catalog', methods=['POST'])
def analyze_by_catalog():
    """
    Analyze satellites by catalog numbers or group names.
    
    Expected JSON payload:
    {
        "catalog_numbers": [25544, 25545],  // or
        "group_name": "stations",  // e.g., "stations", "debris", "active"
        "forecast_days": 30  // optional
    }
    
    Returns:
        JSON response with analysis results
    """
    try:
        # Get request data
        data = request.get_json()
        if not data:
            return handle_api_error("Request body must contain valid JSON")
        
        catalog_numbers = data.get('catalog_numbers')
        group_name = data.get('group_name')
        
        if not catalog_numbers and not group_name:
            return handle_api_error("Must provide either 'catalog_numbers' or 'group_name'")
        
        if catalog_numbers and group_name:
            return handle_api_error("Cannot specify both 'catalog_numbers' and 'group_name'")
        
        # Validate forecast days
        forecast_days = data.get('forecast_days', 30)
        is_valid, error_msg = DataValidationService.validate_forecast_days(forecast_days)
        if not is_valid:
            return handle_api_error(f"Invalid forecast_days: {error_msg}")
        
        # Determine what to fetch
        if catalog_numbers:
            if not isinstance(catalog_numbers, list):
                return handle_api_error("'catalog_numbers' must be a list")
            
            if len(catalog_numbers) > 20:  # Limit for catalog fetching
                return handle_api_error("Cannot fetch more than 20 satellites by catalog number")
            
            for cat_num in catalog_numbers:
                if not isinstance(cat_num, int) or cat_num <= 0:
                    return handle_api_error(f"Invalid catalog number: {cat_num}")
            
            identifiers = catalog_numbers
            logger.info(f"Processing analysis for catalog numbers: {catalog_numbers}")
            
        else:  # group_name
            if not isinstance(group_name, str):
                return handle_api_error("'group_name' must be a string")
            
            valid_groups = ['stations', 'debris', 'active', 'analyst', 'weather', 'noaa', 
                          'cosmos-2251-debris', 'iridium-33-debris']
            if group_name not in valid_groups:
                return handle_api_error(f"Invalid group_name. Valid options: {valid_groups}")
            
            identifiers = [group_name]
            logger.info(f"Processing analysis for group: {group_name}")
        
        # Fetch and process
        result = debris_service.process_multiple_satellites(identifiers, forecast_days)
        
        if "error" in result:
            status = 503 if result.get("status") == "source_outage" else 400
            return handle_api_error(result["error"], status)
        if not result.get("individual_results") and result.get("processing_errors"):
            first = result["processing_errors"][0]
            status = 503 if first.get("status") == "source_outage" else 400
            return handle_api_error(first.get("error") or "catalog analysis failed", status)
        
        return jsonify(create_api_response(result, f"Catalog analysis completed"))
        
    except Exception as e:
        logger.error(f"Catalog analysis error: {e}")
        return handle_api_error(f"Catalog analysis failed: {str(e)}", 500)


@api_bp.route('/report/risk', methods=['POST'])
def generate_risk_report():
    """
    Generate comprehensive risk assessment report.
    
    Expected JSON payload:
    {
        "analysis_results": {
            // Results from previous analysis calls
        }
    }
    
    Returns:
        JSON response with formatted risk report
    """
    try:
        # Get request data
        data = request.get_json()
        if not data:
            return handle_api_error("Request body must contain valid JSON")
        
        analysis_results = data.get('analysis_results')
        if not analysis_results:
            return handle_api_error("Missing required field: analysis_results")
        
        # Validate analysis results structure
        if not isinstance(analysis_results, dict):
            return handle_api_error("'analysis_results' must be a dictionary")
        
        required_fields = ['individual_results']
        if not all(field in analysis_results for field in required_fields):
            return handle_api_error(f"Missing required fields in analysis_results: {required_fields}")
        
        # Generate report
        logger.info("Generating comprehensive risk report")
        report = debris_service.generate_risk_report(analysis_results)
        
        if "error" in report:
            return handle_api_error(report["error"])
        
        return jsonify(create_api_response(report, "Risk report generated successfully"))
        
    except Exception as e:
        logger.error(f"Risk report generation error: {e}")
        return handle_api_error(f"Report generation failed: {str(e)}", 500)


@api_bp.route('/satellites/high-risk', methods=['POST'])
def get_high_risk_satellites():
    """
    Filter and rank satellites by risk level.
    
    Expected JSON payload:
    {
        "satellite_data": [
            // Array of satellite analysis results
        ],
        "risk_threshold": 0.4  // optional, default from config
    }
    
    Returns:
        JSON response with sorted high-risk satellites
    """
    try:
        # Get request data
        data = request.get_json()
        if not data:
            return handle_api_error("Request body must contain valid JSON")
        
        satellite_data = data.get('satellite_data')
        if not satellite_data:
            return handle_api_error("Missing required field: satellite_data")
        
        if not isinstance(satellite_data, list):
            return handle_api_error("'satellite_data' must be a list")
        
        # Get high-risk satellites
        logger.info(f"Filtering {len(satellite_data)} satellites for high risk")
        high_risk_satellites = debris_service.get_high_risk_satellites(satellite_data)
        
        response_data = {
            'high_risk_satellites': high_risk_satellites,
            'total_analyzed': len(satellite_data),
            'high_risk_count': len(high_risk_satellites),
            'risk_threshold_used': debris_service.risk_threshold_medium
        }
        
        return jsonify(create_api_response(response_data, f"Found {len(high_risk_satellites)} high-risk satellites"))
        
    except Exception as e:
        logger.error(f"High-risk filtering error: {e}")
        return handle_api_error(f"Risk filtering failed: {str(e)}", 500)


@api_bp.route('/cache/clear', methods=['POST'])
def clear_cache():
    """
    Clear the TLE data cache.
    
    Returns:
        JSON response confirming cache clearance
    """
    try:
        debris_service.tle_parser.clear_cache()
        logger.info("TLE cache cleared successfully")
        
        return jsonify(create_api_response(
            {'cache_cleared': True}, 
            "TLE cache cleared successfully"
        ))
        
    except Exception as e:
        logger.error(f"Cache clear error: {e}")
        return handle_api_error(f"Cache clear failed: {str(e)}", 500)


@api_bp.route('/cache/stats', methods=['GET'])
def get_cache_stats():
    """
    Get TLE cache statistics.
    
    Returns:
        JSON response with cache statistics
    """
    try:
        cache_stats = debris_service.tle_parser.get_cache_stats()
        
        return jsonify(create_api_response(
            cache_stats, 
            "Cache statistics retrieved successfully"
        ))
        
    except Exception as e:
        logger.error(f"Cache stats error: {e}")
        return handle_api_error(f"Cache stats retrieval failed: {str(e)}", 500)


@api_bp.route('/screen/conjunction', methods=['POST'])
def screen_conjunction():
    """Geometric close-approach screening. Not a collision probability."""
    from datetime import datetime, timedelta, timezone

    from ..services.screening_service import ScreeningInputError

    try:
        data = request.get_json()
        if not data:
            return handle_api_error("Request body must contain valid JSON")
        protected = data.get("protected_tle")
        debris = data.get("debris_tles", "")
        if isinstance(debris, list):
            debris = "\n".join(debris)
        if not protected or not debris:
            return handle_api_error("protected_tle and debris_tles are required")
        try:
            start = datetime.fromisoformat(data["start_utc"].replace("Z", "+00:00"))
        except (KeyError, ValueError, AttributeError):
            return handle_api_error("start_utc must be an ISO-8601 UTC timestamp")
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        try:
            horizon = timedelta(seconds=float(data.get("horizon_seconds", 6 * 3600)))
            interval = timedelta(seconds=float(data.get("sample_interval_seconds", 60)))
            distance = float(data.get("screening_distance_km", 50))
        except (TypeError, ValueError):
            return handle_api_error("horizon, interval, and distance must be numeric")
        result = debris_service.screen(protected, debris, start, horizon, interval, distance)
        return jsonify(create_api_response(result, "Close-approach screening completed"))
    except ScreeningInputError as exc:
        return handle_api_error(str(exc))
    except ValueError as exc:
        return handle_api_error(str(exc))
    except Exception as exc:
        logger.error("Conjunction screening error: %s", exc)
        return handle_api_error(f"Screening failed: {exc}", 500)


@api_bp.route('/catalog-replay/reveal', methods=['GET'])
def catalog_replay_reveal():
    """Propagate one selected historical forecast and compare the later catalog state."""
    from ..models.propagation import PropagationError
    from ..services.catalog_replay import CatalogReplayService, ReplayInputError

    catalog_raw = request.args.get("catalog_id")
    forecast_epoch = request.args.get("forecast_epoch", "")
    try:
        catalog_id = int(catalog_raw)
    except (TypeError, ValueError):
        return handle_api_error("catalog_id must be an integer")
    if not forecast_epoch:
        return handle_api_error("forecast_epoch is required")
    try:
        result = CatalogReplayService().reveal(catalog_id, forecast_epoch)
    except ReplayInputError as exc:
        return handle_api_error(str(exc), 404)
    except PropagationError as exc:
        return handle_api_error(f"propagation_failed: {exc}", 422)
    return jsonify(create_api_response(result, "Later catalog estimate revealed"))


@api_bp.route('/demo/screening', methods=['GET'])
def demo_screening():
    """Screen the committed fixture. This does not contact CelesTrak."""
    from datetime import datetime, timedelta, timezone
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[2] / "benchmarks" / "fixture_catalog.tle"
    text = fixture.read_text(encoding="utf-8")
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    protected, debris = blocks[0], "\n".join(blocks[1:])
    start = datetime(2000, 6, 27, 18, 50, 19, tzinfo=timezone.utc)
    try:
        result = debris_service.screen(
            protected,
            debris,
            start,
            timedelta(minutes=30),
            timedelta(seconds=60),
            50.0,
        )
        result["data_source"] = "committed fixture benchmarks/fixture_catalog.tle"
        return jsonify(create_api_response(result, "Sample screening completed"))
    except Exception as exc:
        logger.error("Demo screening error: %s", exc)
        return handle_api_error(f"Sample screening failed: {exc}", 500)


@api_bp.route('/snapshots', methods=['POST'])
def create_snapshot():
    """Store provenance for a caller-supplied element set. No network call."""
    try:
        data = request.get_json()
        if not data or "tle_text" not in data:
            return handle_api_error("tle_text is required")
        snapshot = debris_service.snapshot_from_text(
            data["tle_text"], data.get("source", "caller-supplied")
        )
        return jsonify(create_api_response(snapshot, "Snapshot created"))
    except Exception as exc:
        logger.error("Snapshot error: %s", exc)
        return handle_api_error(f"Snapshot failed: {exc}", 500)


@api_bp.route('/model/info', methods=['GET'])
def get_model_info():
    """
    Get information about the AI models.
    
    Returns:
        JSON response with model information and metrics
    """
    try:
        model_info = debris_service.predictor.get_model_info()
        
        return jsonify(create_api_response(
            model_info, 
            "Model information retrieved successfully"
        ))
        
    except Exception as e:
        logger.error(f"Model info error: {e}")
        return handle_api_error(f"Model info retrieval failed: {str(e)}", 500)


@api_bp.errorhandler(404)
def not_found_error(error):
    """Handle 404 errors for API routes."""
    return handle_api_error("API endpoint not found", 404)


@api_bp.errorhandler(405)
def method_not_allowed_error(error):
    """Handle 405 errors for API routes."""
    return handle_api_error("HTTP method not allowed for this endpoint", 405)


@api_bp.errorhandler(413)
def payload_too_large_error(error):
    """Handle 413 errors for large payloads."""
    return handle_api_error("Request payload too large", 413)


@api_bp.errorhandler(500)
def internal_server_error(error):
    """Handle 500 errors for API routes."""
    logger.error(f"Internal server error: {error}")
    return handle_api_error("Internal server error occurred", 500)