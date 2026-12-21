import React from "react";

interface NeuroScanLogoProps {
  className?: string;
}

export const NeuroScanLogo: React.FC<NeuroScanLogoProps> = ({
  className = "w-7 h-7 md:w-[30px] md:h-[30px] shrink-0",
}) => (
  <svg
    viewBox="0 0 32 32"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
    className={className}
  >
    {/* Left hemisphere: simplified human brain outline (dark navy) */}
    <path
      d="M15 5.4C11.2 5.0 7.8 7.1 7.4 10.2C5.3 11.2 4.6 14.1 5.6 16.7C5.1 19.3 6.6 22.2 9.5 23.4C10.7 25.4 13.1 26.2 15 25.2"
      stroke="#0F172A"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    <path
      d="M12.2 9.5C10.0 9.8 9.4 11.9 11.2 13.1"
      stroke="#0F172A"
      strokeWidth="1.6"
      strokeLinecap="round"
    />
    <path
      d="M11.6 16.8C9.4 17.2 9.4 19.7 11.8 20.6"
      stroke="#0F172A"
      strokeWidth="1.6"
      strokeLinecap="round"
    />
    <path
      d="M15 7.4V23.4"
      stroke="#0F172A"
      strokeWidth="1.4"
      strokeLinecap="round"
      strokeOpacity="0.35"
    />

    {/* Right hemisphere: AI neural-network & circuit traces (teal #009688) */}
    <path
      d="M17 5.4C20.8 5.0 24.2 7.1 24.6 10.2C26.7 11.2 27.4 14.1 26.4 16.7C26.9 19.3 25.4 22.2 22.5 23.4C21.3 25.4 18.9 26.2 17 25.2"
      stroke="#009688"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    <path
      d="M17 8.4V22.8"
      stroke="#009688"
      strokeWidth="1.5"
      strokeLinecap="round"
    />
    <path
      d="M17 11.5H19.4L21.3 9.7"
      stroke="#009688"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    <path
      d="M17 15.6H22.4"
      stroke="#009688"
      strokeWidth="1.5"
      strokeLinecap="round"
    />
    <path
      d="M17 19.7H19.4L21.3 21.5"
      stroke="#009688"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    <circle cx="21.7" cy="9.4" r="1.55" fill="#009688" />
    <circle cx="23.0" cy="15.6" r="1.55" fill="#009688" />
    <circle cx="21.7" cy="21.8" r="1.55" fill="#009688" />
  </svg>
);
