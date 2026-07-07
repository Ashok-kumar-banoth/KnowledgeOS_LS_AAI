"""
Main entry point for KnowledgeOS application.

This module initializes the application, loads configuration,
and sets up logging for the AI platform.
"""

from config.settings import settings
from utils.logger import logger


def main() -> None:
    """
    Main application entry point.
    
    Initializes KnowledgeOS:
    - Loads environment configuration
    - Sets up logging
    - Verifies system readiness
    - Prints startup message
    """
    # Print startup banner
    print("\n" + "=" * 50)
    print("KnowledgeOS AI Platform Starting...")
    print("=" * 50 + "\n")
    
    try:
        # Verify configuration loaded
        logger.info(f"Application: {settings.app_name}")
        logger.info(f"Version: {settings.app_version}")
        logger.info(f"Environment loaded successfully")
        logger.info(f"Debug mode: {settings.debug}")
        logger.info(f"Log level: {settings.log_level}")
        
        # Validate configurations
        settings.validate_required_configs()
        logger.info("Configuration validation passed")
        
        print("\n" + "=" * 50)
        print("✓ Environment loaded successfully")
        print("✓ System ready")
        print("=" * 50 + "\n")
        
        logger.info("KnowledgeOS ready to start")
        
    except Exception as e:
        logger.error(f"Failed to initialize KnowledgeOS: {str(e)}")
        raise


if __name__ == "__main__":
    main()
