#include "../include/database.hpp"
#include <syncstream>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <string>

int telemetry_callback(void *data, int argc, char **argv, char **column_name) {
    long long min_ts = 0, max_ts = 0;
    int max_q = 0, dropped = 0;
    double avg_q = 0.0, max_fps = 0.0, avg_fps = 0.0;
    bool is_aggregate_summary = false;

    for (int i = 0; i < argc; ++i) {
        if (!column_name[i] || !argv[i]) continue;
        std::string col = column_name[i];
        std::string val = argv[i];

        try {
            if (col == "min_time_stamp_ms") { min_ts = std::stoll(val); is_aggregate_summary = true; }
            else if (col == "max_time_stamp_ms") { max_ts = std::stoll(val); is_aggregate_summary = true; }
            else if (col == "max_queue_size") { max_q = std::stoi(val); is_aggregate_summary = true; }
            else if (col == "avg_queue_size") { avg_q = std::stod(val); is_aggregate_summary = true; }
            else if (col == "max_fps") { max_fps = std::stod(val); is_aggregate_summary = true; }
            else if (col == "avg_fps") { avg_fps = std::stod(val); is_aggregate_summary = true; }
            else if (col == "total_dropped_frames") { dropped = std::stoi(val); is_aggregate_summary = true; }
            else {
                std::cout << "  " << col << ": " << val << "\n";
            }
        } catch (...) {
            std::cout << "  " << col << ": " << val << "\n";
        }
    }

    if (is_aggregate_summary) {
        double elapsed_sec = (max_ts >= min_ts && min_ts > 0) ? (max_ts - min_ts) / 1000.0 : 0.0;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Elapsed Time:        " << elapsed_sec << " s\n";
        std::cout << "  Average Throughput:  " << avg_fps << " FPS\n";
        std::cout << "  Peak Throughput:     " << max_fps << " FPS\n";
        std::cout << "  Average Queue Depth: " << avg_q << " frames\n";
        std::cout << "  Max Queue Depth:     " << max_q << " frames\n";
        std::cout << "  Total Dropped:       " << dropped << " frames\n";
    }

    return 0;
}

/*
* functions to implement -
*     1. constructor
*     2. create table (if not exists)
*     3. insert into table
*     4. display from table
*     5. destructor
*/

/*
 * return values -
 * 0 - successful
 * 1 - failure
 */

Database::Database(const std::string &db_name) {
    exit = sqlite3_open(db_name.c_str(), &db);
    if (exit != SQLITE_OK) {
        std::osyncstream(std::cout) << "Failed to open database: " << db << ": " << sqlite3_errmsg(db) << "\n";
    } else {
        create_table();
    }
}


int Database::create_table() {
    query = "CREATE TABLE IF NOT EXISTS telemetry ("
            "ID INTEGER PRIMARY KEY AUTOINCREMENT,"
            "FRAME_NO INTEGER NOT NULL,"
            "TIME_STAMP_MS INTEGER NOT NULL,"
            "QUEUE_SIZE INTEGER NOT NULL,"
            "FPS REAL,"
            "DROPPED_FRAMES INTEGER NOT NULL DEFAULT 0);";

    err_msg = nullptr, exit = -1;
    exit = sqlite3_exec(db, query.c_str(), nullptr, nullptr, &err_msg);

    if (exit != SQLITE_OK) {
        std::osyncstream(std::cerr) << "Database error (create_table): " << err_msg << "\n";
        sqlite3_free(err_msg);
        return 1;
    }
    return 0;
}

int Database::log_frame(int frame_no, int queue_size, float fps, int dropped_frames) {
    auto timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    return insert_telemetry(frame_no, timestamp_ms, queue_size, fps, dropped_frames);
}

int Database::insert_telemetry(int frame_no, long long timestamp_ms, int queue_size, float fps, int dropped_frames) {
    query = "INSERT INTO telemetry (FRAME_NO, TIME_STAMP_MS, QUEUE_SIZE, FPS, DROPPED_FRAMES) VALUES ("
    + std::to_string(frame_no) + ", "
    + std::to_string(timestamp_ms) + ", "
    + std::to_string(queue_size) + ", "
    + std::to_string(fps) + ", "
    + std::to_string(dropped_frames) + ");";

    err_msg = nullptr, exit = -1;
    exit = sqlite3_exec(db, query.c_str(), nullptr, nullptr, &err_msg);

    if (exit != SQLITE_OK) {
        std::osyncstream(std::cerr) << "Database error (create_table): " << err_msg << "\n";
        sqlite3_free(err_msg);
        return 1;
    }
    return 0;
}

int Database::display_telemetry() {
    query = "SELECT * FROM telemetry;";
    err_msg = nullptr, exit = -1;
    exit = sqlite3_exec(db, query.c_str(), telemetry_callback, nullptr, &err_msg);

    if (exit != SQLITE_OK) {
        std::osyncstream(std::cerr) << "Database error (create_table): " << err_msg << "\n";
        sqlite3_free(err_msg);
        return 1;
    }
    return 0;
}

int Database::display_telemetry_metrics() {
    query = "SELECT "
            "MIN(TIME_STAMP_MS) AS min_time_stamp_ms, "  // min, max time_stamp
            "MAX(TIME_STAMP_MS) AS max_time_stamp_ms, "
            "MAX(QUEUE_SIZE) AS max_queue_size, "        // max, avg queue_size
            "AVG(QUEUE_SIZE) AS avg_queue_size, "
            "MAX(FPS) AS max_fps, "                      // max, avg fps
            "AVG(FPS) AS avg_fps, "
            "MAX(DROPPED_FRAMES) AS total_dropped_frames "
            "FROM telemetry";
    err_msg = nullptr, exit = -1;
    exit = sqlite3_exec(db, query.c_str(), telemetry_callback, nullptr, &err_msg);

    if (exit != SQLITE_OK) {
        std::osyncstream(std::cerr) << "Database error (display_telemetry metrics): " << err_msg << "\n";
        sqlite3_free(err_msg);
        return 1;
    }
    return 0;
}

Database::~Database() {
    if (db) {
        sqlite3_close(db);
        db = nullptr;
    }
}



